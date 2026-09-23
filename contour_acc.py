import numpy as np
import cv2
import torch
import math
from PIL import Image

def db_eval_iou(annotation, segmentation, void_pixels=None):
    """ Compute region similarity as the Jaccard Index.
    Arguments:
        annotation   (ndarray): binary annotation   map.
        segmentation (ndarray): binary segmentation map.
        void_pixels  (ndarray): optional mask with void pixels

    Return:
        jaccard (float): region similarity
    """
    assert annotation.shape == segmentation.shape, \
        f'Annotation({annotation.shape}) and segmentation:{segmentation.shape} dimensions do not match.'
    annotation = annotation.astype(bool)
    segmentation = segmentation.astype(bool)

    if void_pixels is not None:
        assert annotation.shape == void_pixels.shape, \
            f'Annotation({annotation.shape}) and void pixels:{void_pixels.shape} dimensions do not match.'
        void_pixels = void_pixels.astype(bool)
    else:
        void_pixels = np.zeros_like(segmentation)

    # Intersection between all sets
    inters = np.sum((segmentation & annotation) & np.logical_not(void_pixels), axis=(-2, -1))
    union = np.sum((segmentation | annotation) & np.logical_not(void_pixels), axis=(-2, -1))

    j = inters / union
    if j.ndim == 0:
        j = 1 if np.isclose(union, 0) else j
    else:
        j[np.isclose(union, 0)] = 1
    return j


def db_eval_boundary(annotation, segmentation, void_pixels=None, bound_th=0.008):
    assert annotation.shape == segmentation.shape
    if void_pixels is not None:
        assert annotation.shape == void_pixels.shape
    if annotation.ndim == 3:
        n_frames = annotation.shape[0]
        f_res = np.zeros(n_frames)
        for frame_id in range(n_frames):
            void_pixels_frame = None if void_pixels is None else void_pixels[frame_id, :, :, ]
            f_res[frame_id] = f_measure(segmentation[frame_id, :, :, ], annotation[frame_id, :, :], void_pixels_frame, bound_th=bound_th)
    elif annotation.ndim == 2:
        f_res = f_measure(segmentation, annotation, void_pixels, bound_th=bound_th)
    else:
        raise ValueError(f'db_eval_boundary does not support tensors with {annotation.ndim} dimensions')
    return f_res


def f_measure(foreground_mask, gt_mask, void_pixels=None, bound_th=0.008):
    """
    Compute mean,recall and decay from per-frame evaluation.
    Calculates precision/recall for boundaries between foreground_mask and
    gt_mask using morphological operators to speed it up.

    Arguments:
        foreground_mask (ndarray): binary segmentation image.
        gt_mask         (ndarray): binary annotated image.
        void_pixels     (ndarray): optional mask with void pixels

    Returns:
        F (float): boundaries F-measure
    """
    assert np.atleast_3d(foreground_mask).shape[2] == 1
    if void_pixels is not None:
        void_pixels = void_pixels.astype(bool)
    else:
        void_pixels = np.zeros_like(foreground_mask).astype(bool)

    bound_pix = bound_th if bound_th >= 1 else \
        np.ceil(bound_th * np.linalg.norm(foreground_mask.shape))

    # Get the pixel boundaries of both masks
    fg_boundary = _seg2bmap(foreground_mask * np.logical_not(void_pixels))
    gt_boundary = _seg2bmap(gt_mask * np.logical_not(void_pixels))


    from skimage.morphology import disk

    # fg_dil = binary_dilation(fg_boundary, disk(bound_pix))
    fg_dil = cv2.dilate(fg_boundary.astype(np.uint8), disk(bound_pix).astype(np.uint8))
    # gt_dil = binary_dilation(gt_boundary, disk(bound_pix))
    gt_dil = cv2.dilate(gt_boundary.astype(np.uint8), disk(bound_pix).astype(np.uint8))

    # Get the intersection
    gt_match = gt_boundary * fg_dil
    fg_match = fg_boundary * gt_dil

    
    # Area of the intersection
    n_fg = np.sum(fg_boundary)
    n_gt = np.sum(gt_boundary)

    # % Compute precision and recall
    if n_fg == 0 and n_gt > 0:
        precision = 1
        recall = 0
    elif n_fg > 0 and n_gt == 0:
        precision = 0
        recall = 1
    elif n_fg == 0 and n_gt == 0:
        precision = 1
        recall = 1
    else:
        precision = np.sum(fg_match) / float(n_fg)
        recall = np.sum(gt_match) / float(n_gt)

    # Compute F measure
    if precision + recall == 0:
        F = 0
    else:
        F = 2 * precision * recall / (precision + recall)

    return F


def _seg2bmap(seg, width=None, height=None):
    """
    From a segmentation, compute a binary boundary map with 1 pixel wide
    boundaries.  The boundary pixels are offset by 1/2 pixel towards the
    origin from the actual segment boundary.
    Arguments:
        seg     : Segments labeled from 1..k.
        width	  :	Width of desired bmap  <= seg.shape[1]
        height  :	Height of desired bmap <= seg.shape[0]
    Returns:
        bmap (ndarray):	Binary boundary map.
     David Martin <dmartin@eecs.berkeley.edu>
     January 2003
    """

    seg = seg.astype(bool)
    seg[seg > 0] = 1

    assert np.atleast_3d(seg).shape[2] == 1

    width = seg.shape[1] if width is None else width
    height = seg.shape[0] if height is None else height

    h, w = seg.shape[:2]

    ar1 = float(width) / float(height)
    ar2 = float(w) / float(h)

    assert not (
        width > w | height > h | abs(ar1 - ar2) > 0.01
    ), "Can" "t convert %dx%d seg to %dx%d bmap." % (w, h, width, height)

    e = np.zeros_like(seg)
    s = np.zeros_like(seg)
    se = np.zeros_like(seg)

    e[:, :-1] = seg[:, 1:]
    s[:-1, :] = seg[1:, :]
    se[:-1, :-1] = seg[1:, 1:]

    b = seg ^ e | seg ^ s | seg ^ se
    b[-1, :] = seg[-1, :] ^ e[-1, :]
    b[:, -1] = seg[:, -1] ^ s[:, -1]
    b[-1, -1] = 0

    if w == width and h == height:
        bmap = b
    else:
        bmap = np.zeros((height, width))
        for x in range(w):
            for y in range(h):
                if b[y, x]:
                    j = 1 + math.floor((y - 1) + height / h)
                    i = 1 + math.floor((x - 1) + width / h)
                    bmap[j, i] = 1

    return bmap

def db_eval(gt_mask, res_mask):
    f = db_eval_boundary(gt_mask, res_mask)
    iou = db_eval_iou(gt_mask, res_mask)
    return {'F': f, 'J': iou}



def __helper_blend_mask__(exo_img, exo_mask, color, save_name):
    alpha=0.5
    input_img = exo_img.permute(1, 2, 0).cpu().detach().numpy().astype(np.uint8) # h,w,c
    binary_mask = torch.squeeze(exo_mask,dim=0).cpu().detach().numpy().astype(np.uint8) # h,w

    mask_image = np.zeros(input_img.shape, np.uint8) # h,w,c
    if color == "green":
        mask_image[:, :, 1] = 255 # color
    elif color=="blue":
        mask_image[:, :, 2] = 255 # color

    mask_image = mask_image * np.repeat(binary_mask[:, :, np.newaxis], 3, axis=2)

    blend_image = input_img[:, :, :]
    pos_idx = binary_mask > 0
    for ind in range(input_img.ndim):
        ch_img1 = input_img[:, :, ind]
        ch_img2 = mask_image[:, :, ind]
        ch_img3 = blend_image[:, :, ind]
        ch_img3[pos_idx] = alpha * ch_img1[pos_idx] + (1 - alpha) * ch_img2[pos_idx]
        blend_image[:, :, ind] = ch_img3
    
    im = Image.fromarray(blend_image)
    im.save(save_name)



def get_bounding_boxes(mask):
        """
        Returns:
            Boxes: tight bounding boxes around bitmasks.
            If a mask is empty, it's bounding box will be all zero.
        """
        boxes = torch.zeros(mask.shape[0], 4, dtype=torch.float32).to(mask.device)
        box_mask = torch.zeros_like(mask).to(mask.device)
        x_any = torch.any(mask, dim=1)
        y_any = torch.any(mask, dim=2)
        for idx in range(mask.shape[0]):
            x = torch.where(x_any[idx, :])[0].int()
            y = torch.where(y_any[idx, :])[0].int()
            if len(x) > 0 and len(y) > 0:
                boxes[idx, :] = torch.as_tensor(
                    [x[0], y[0], x[-1] + 1, y[-1] + 1], dtype=torch.float32
                )
                x1, y1, x2, y2 = x[0], y[0], x[-1] + 1, y[-1] + 1
        
                box_mask[idx, y1:y2, x1:x2]=1
        return boxes, box_mask



def eval_mask_centers(gt_mask, pred_mask):
    # cannot handle all batch being 0
    # expect size (b, h, w)
    h=pred_mask.shape[1]
    gt_mask, pred_mask = gt_mask.reshape((gt_mask.shape[0],-1)), pred_mask.reshape((pred_mask.shape[0],-1))

    # excludes zero pred and zero gnd
    temp=(gt_mask.sum(-1)*pred_mask.sum(-1))
    non_zero_indices=np.nonzero(temp)
    if len(non_zero_indices[0])==0:
        return 0.
    else:
        gt_mask=gt_mask[non_zero_indices]
        pred_mask=pred_mask[non_zero_indices]

        # create indices mat
        index=np.arange(start=0, stop=h, step=1.).reshape(1,h)
        y_index=np.repeat(index, h, axis=0)
        x_index=np.repeat(index.transpose(), h, axis=1)

        y_index=np.repeat(y_index[np.newaxis,:, :], gt_mask.shape[0], axis=0).reshape(gt_mask.shape[0],-1)
        x_index=np.repeat(x_index[np.newaxis,:, :], gt_mask.shape[0], axis=0).reshape(gt_mask.shape[0],-1)
        
        # gt center, assume gt pixels >=1 
        gnd_x=((gt_mask*x_index).sum(-1))/(gt_mask.sum(-1))
        gnd_y=((gt_mask*y_index).sum(-1))/(gt_mask.sum(-1))
        # pred, assume gt pixels >=1
        pred_x=((pred_mask *x_index).sum(-1))/((pred_mask).sum(-1))
        pred_y=((pred_mask *y_index).sum(-1))/((pred_mask).sum(-1))

        dis=np.sqrt(np.square(pred_x-gnd_x)+np.square(pred_y-gnd_y))/678.8

        return np.mean(dis)



def compute_size_boundry_centroid(binary_mask):
    is_empty = not np.any(binary_mask)
    H, W = binary_mask.shape
    if is_empty:
        return (0, 0), (H//2, W//2), (W//2, W//2, H//2, H//2)
    else:
        y, x = np.where(binary_mask == True)
        left_boundary = np.min(x)
        right_boundary = np.max(x)
        top_boundary = np.min(y)
        bottom_boundary = np.max(y)

        centroid_x = int(left_boundary + right_boundary) // 2
        centroid_y = int(top_boundary + bottom_boundary) // 2

        width, height = right_boundary - left_boundary + 1, bottom_boundary - top_boundary + 1

    return (width, height), (centroid_x, centroid_y), (left_boundary, right_boundary, top_boundary, bottom_boundary)



def eval_mask_box_centers(gt_mask, pred_mask):
    lscore=0
    for i in range(gt_mask.shape[0]):
        (width_g, height_g), (centroid_x_g, centroid_y_g), (left_boundary_g, right_boundary_g, top_boundary_g, bottom_boundary_g)=\
            compute_size_boundry_centroid(gt_mask[i])
        (width_p, height_p), (centroid_x_p, centroid_y_p), (left_boundary_p, right_boundary_p, top_boundary_p, bottom_boundary_p)=\
            compute_size_boundry_centroid(pred_mask[i])
        centroid_distance = np.sqrt((centroid_x_g - centroid_x_p)**2 + (centroid_y_g - centroid_y_p)**2)
        
        lscore =lscore+ centroid_distance /678.9
    return lscore/gt_mask.shape[0]


# def eval_mask_box_centers_pytorch(gt_mask, pred_mask):
#     gnd_centers=torch.zeros(gt_mask.size()[0],2)
#     pred_centers=torch.zeros(gt_mask.size()[0],2)
    
