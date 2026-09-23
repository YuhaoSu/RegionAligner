r""" Dense Cross-Query-and-Support Attention Weighted Mask Aggregation for Few-Shot Segmentation """
from functools import reduce
from operator import add

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet

from .base.swin_transformer import SwinTransformer
from model.base.transformer import MultiHeadedAttention, PositionalEncoding

import time
import math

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


def dice_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        num_masks: float,
    ):
    """
    Compute the DICE loss, similar to generalized IOU for masks
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    """
    inputs, targets = inputs.flatten(1), targets.flatten(1)
    inputs = inputs.sigmoid()
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)

    loss = 1 - (numerator + 1) / (denominator + 1)
    # print('dice', loss.sum() / num_masks)
    return loss.sum() / num_masks

def vectorized_dice_coefficient(pred_masks, gnd_masks, eps=1e-6):
    """
    Compute the matrix of Dice scores between every pair (i, j) 
    of predicted mask i and ground-truth mask j, *vectorized*.

    pred_masks: (K, 1, H, W) float. We'll sigmoid before computing dice.
    gnd_masks : (K, 1, H, W) float or binary
    returns: (K, K) matrix dice[i,j]
      where dice[i,j] = 2 * (pred[i] * gnd[j]).sum() / (pred[i].sum() + gnd[j].sum()).
    """
    # Flatten each mask into shape (K, H*W) so we can compute pairwise sums.
    pred = pred_masks.sigmoid().flatten(start_dim=1)  # => shape (K, H*W)
    gnd  = gnd_masks.flatten(start_dim=1)             # => shape (K, H*W)

    # intersection[i,j] = sum over all pixels of (pred[i] * gnd[j])
    # We can do this with a batched "outer product" via einsum or matmul.
    intersection = torch.einsum("ik,jk->ij", pred, gnd)  # shape (K, K)

    # sum_pred[i] = sum of pred[i] over all pixels
    sum_pred = pred.sum(dim=1)  # shape (K,)
    # sum_gnd[j]  = sum of gnd[j]  over all pixels
    sum_gnd  = gnd.sum(dim=1)   # shape (K,)

    # union[i,j] = sum_pred[i] + sum_gnd[j]
    union = sum_pred.unsqueeze(1) + sum_gnd.unsqueeze(0)  # shape (K, K)

    # dice[i,j] = (2.0 * intersection + eps) / (union + eps)
    dice_matrix = (2.0 * intersection + eps) / (union + eps)
    return dice_matrix

def region_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        regions: torch.Tensor,
        num_masks: float,
    ):
    """
    intersection of region and input over mask gnd
    """
    inputs, regions, targets = inputs.flatten(1), regions.flatten(1), targets.flatten(1) 
    inputs = inputs.sigmoid()
    numerator = (inputs * regions).sum(-1)
    denominator = targets.sum(-1)
    loss = torch.max(torch.zeros(1,device=inputs.device), 1 - (numerator + 1) / (denominator + 1) )
    return loss.sum() / num_masks


def rounding_region_loss(
        inputs: torch.Tensor,
        query_mask: torch.Tensor,
        regions: torch.Tensor,
        num_masks: float,
        theta: float,
    ):
    """
    intersection of region and input over mask gnd
    """
    inputs, regions, query_mask = inputs.flatten(1), regions.flatten(1), query_mask.flatten(1) 
    inputs = inputs.sigmoid()
    numerator = (inputs * regions).sum(-1)
    denominator = query_mask.sum(-1) * theta
    loss = torch.max(torch.zeros(1,device=inputs.device), 1 - (numerator + 1) / (denominator + 1) )
    return loss.sum() / num_masks


# def region_object_loss(
#         inputs: torch.Tensor,
#         targets: torch.Tensor,
#         regions: torch.Tensor,
#         num_masks: float,
#     ):
#     """
#     intersection of region and input over mask gnd
#     """
#     region_boxes,_=get_bounding_boxes(regions)
#     inputs, regions, targets = inputs.flatten(1), regions.flatten(1), targets.flatten(1) 
#     inputs = inputs.sigmoid()
#     # size, old
#     # size_obj_numerator=torch.sqrt(torch.square((inputs).sum(-1) - targets.sum(-1)))
#     # size_obj_denominator= torch.ones_like(regions, device=regions.device).sum(-1)
#     # size_obj_loss= (size_obj_numerator+1)/(size_obj_denominator+1)
    
#     # new size, aim to stablize
#     inputs_normalized = inputs.sum(-1) / (inputs.size(-1)+ 1e-6)
#     targets_normalized = targets.sum(-1) / (targets.size(-1) +1e-6)
#     size_obj_loss = torch.sqrt(torch.square(inputs_normalized - targets_normalized))
    
#     # loc
#     # index=torch.arange(start=1, end=481, step=1. ,device=inputs.device).to(float).view(1,480) #480*480 (1,480)
#     # y_index=index.repeat(480,1)
#     # x_index=index.t().repeat(1,480)
#     # y_index=y_index.repeat(inputs.size()[0],1,1).flatten(1)
#     # x_index=x_index.repeat(inputs.size()[0],1,1).flatten(1)
#     # pred_x=((inputs *x_index).sum(-1))/((inputs ).sum(-1)+1)
#     # pred_y=((inputs *y_index).sum(-1))/((inputs ).sum(-1)+1)

#     # gnd_x=((targets*x_index).sum(-1))/(targets.sum(-1)+1)
#     # gnd_y=((targets*y_index).sum(-1))/(targets.sum(-1)+1)
#     # loc_obj_numerator=torch.sqrt(torch.square(pred_x-gnd_x)+torch.square(pred_y-gnd_y))
#     # loc_obj_denominator=torch.sqrt(torch.square(region_boxes[:,0]-region_boxes[:,2])+\
#     #                                torch.square(region_boxes[:,1]-region_boxes[:,3]))
    
#     # loc_obj_loss= (loc_obj_numerator+1)/(loc_obj_denominator+1)
#     h=480
#     index = torch.linspace(0, 1, steps=h, device=inputs.device, dtype=inputs.dtype).view(1, h)
#     y_index=index.repeat(h,1)
#     x_index=index.t().repeat(1,h)
#     y_index=y_index.repeat(inputs.size()[0],1,1).flatten(1)
#     x_index=x_index.repeat(inputs.size()[0],1,1).flatten(1)

#     pred_x=((inputs *x_index).sum(-1))/((inputs ).sum(-1)+ 1e-6)
#     pred_y=((inputs *y_index).sum(-1))/((inputs ).sum(-1)+1e-6)

#     gnd_x=((targets*x_index).sum(-1))/(targets.sum(-1)+1e-6)
#     gnd_y=((targets*y_index).sum(-1))/(targets.sum(-1)+1e-6)
    
#     loc_obj_loss=torch.sqrt(
#         torch.square(pred_x-gnd_x)+torch.square(pred_y-gnd_y)
#         )


#     return 20*size_obj_loss.sum() / (num_masks + 1e-6), \
#         5*loc_obj_loss.sum() / (num_masks + 1e-6)



def region_object_loss(inputs: torch.Tensor,
                                targets: torch.Tensor,
                                regions: torch.Tensor,
                                num_masks: float,
                                spatial_size: int = 480):
    """
    Improved loss function for segmentation models that calculates a size loss and a
    localization loss in a numerically stable way using smooth L1 loss.
    
    Args:
        inputs (torch.Tensor): Model outputs (logits) with shape (B, H, W) or flattened (B, H*W).
        targets (torch.Tensor): Ground truth masks with shape (B, H, W) or flattened (B, H*W).
        regions (torch.Tensor): Additional region data (used here for bounding box extraction).
        num_masks (float): Number of masks (used for normalization).
        spatial_size (int, optional): The height/width of the input images. If not provided,
                                      it will be deduced assuming a square image.
    
    Returns:
        tuple: (total_size_loss, total_loc_loss)
    """
    
    # (Optional) Use region information (e.g., to compute bounding boxes) if needed.
    # region_boxes, _ = get_bounding_boxes(regions)  # Assuming this function exists
    
    # If spatial_size is not provided, try to deduce it from the inputs.
    # if spatial_size is None:
    #     if inputs.dim() == 3:
    #         spatial_size = inputs.size(1)
    #     elif inputs.dim() == 2:
    #         # Deduce the side length assuming the input is square.
    #         spatial_size = int(math.sqrt(inputs.size(1)))
    #         assert spatial_size * spatial_size == inputs.size(1), "Input tensor is not square; please specify spatial_size."
    #     else:
    #         raise ValueError("Unexpected input dimensions.")
    
    # If inputs are not flattened (i.e. shape is (B, H, W)), flatten them.
    if inputs.dim() > 2:
        inputs = inputs.flatten(1)   # (B, H*W)
        targets = targets.flatten(1)
        regions = regions.flatten(1)  # if regions are used later

    # Apply sigmoid to convert logits to probabilities and clip extreme values.
    inputs = torch.clamp(inputs.sigmoid(), min=1e-4, max=1-1e-4)
    
    # ----- Size (Intensity) Loss -----
    # Compute normalized sum of pixel intensities
    inputs_normalized = inputs.sum(-1) / (inputs.size(-1) + 1e-6)
    targets_normalized = targets.sum(-1) / (targets.size(-1) + 1e-6)
    
    # Use Smooth L1 loss for robust size difference estimation.
    size_obj_loss = F.smooth_l1_loss(inputs_normalized, targets_normalized, reduction='none')
    
    # ----- Localization Loss -----
    # Generate spatial indices from 0 to 1 for a grid of shape (spatial_size, spatial_size)
    h = spatial_size
    lin_space = torch.linspace(0, 1, steps=h, device=inputs.device, dtype=inputs.dtype)
    y_index = lin_space.view(1, h).repeat(h, 1)  # shape (h, h)
    x_index = lin_space.view(h, 1).repeat(1, h)    # shape (h, h)
    
    # Flatten indices and expand to batch size.
    B = inputs.size(0)
    x_index = x_index.flatten().unsqueeze(0).expand(B, -1)  # (B, h*h)
    y_index = y_index.flatten().unsqueeze(0).expand(B, -1)
    
    # Clamp the sums to avoid division by near-zero values.
    inputs_sum = torch.clamp(inputs.sum(-1), min=1e-3)
    targets_sum = torch.clamp(targets.sum(-1), min=1e-3)
    
    # Compute predicted (x, y) coordinates.
    pred_x = (inputs * x_index).sum(-1) / inputs_sum
    pred_y = (inputs * y_index).sum(-1) / inputs_sum
    
    # Compute ground truth (x, y) coordinates.
    gnd_x = (targets * x_index).sum(-1) / targets_sum
    gnd_y = (targets * y_index).sum(-1) / targets_sum
    
    # Stack coordinates and compute Smooth L1 loss over the coordinate differences.
    pred_coords = torch.stack([pred_x, pred_y], dim=1)  # (B, 2)
    gnd_coords = torch.stack([gnd_x, gnd_y], dim=1)      # (B, 2)
    loc_obj_loss = F.smooth_l1_loss(pred_coords, gnd_coords, reduction='none').sum(dim=1)
    
    # ----- Combine Losses -----
    # Ensure num_masks is not zero for normalization.
    norm = num_masks if num_masks > 0 else 1e-6
    total_size_loss = 50 * size_obj_loss.sum() / norm
    total_loc_loss = 1 * loc_obj_loss.sum() / norm
    
    return total_size_loss, total_loc_loss



def negative_region_loss(
        inputs: torch.Tensor,
        regions: torch.Tensor,
        num_masks: float,
    ):
    """
    intersection of region and input over mask gnd
    """
    neg_regions=torch.ones_like(regions, device=regions.device) - regions
    inputs, neg_regions = inputs.flatten(1) , neg_regions.flatten(1)
    inputs = inputs.sigmoid()
    numerator = (inputs * neg_regions).sum(-1) # goal: (n, 2)
    denominator =  neg_regions.sum(-1) # (n.2) * (n,2)
    loss = (numerator + 1) / (denominator + 1) # (n ,2)
    return loss.sum() / num_masks


class DCAMA_noback(nn.Module):

    def __init__(self, backbone, pretrained_path, use_original_imgsize):
        super(DCAMA_noback, self).__init__()

        self.backbone = backbone
        self.use_original_imgsize = use_original_imgsize

        # define model
        self.feat_channels = [128, 256, 512, 1024]
        self.nlayers = [2, 2, 18, 2]
        self.lids = reduce(add, [[i + 1] * x for i, x in enumerate(self.nlayers)])
        self.stack_ids = torch.tensor(self.lids).bincount()[-4:].cumsum(dim=0)
        self.model = DCAMA_model(in_channels=self.feat_channels, stack_ids=self.stack_ids)

        self.cross_entropy_loss = nn.CrossEntropyLoss()
        self.region_cross_entropy_loss= nn.CrossEntropyLoss(ignore_index=255)
        
        self.bce_with_logits_loss = nn.BCEWithLogitsLoss(reduction="none")

    

    def forward(self, query_feats, support_feats, support_mask):
        logit_mask = self.model(query_feats, support_feats, support_mask.clone())

        return logit_mask
    

    def extract_feats(self, feature_extractor, img):
        r""" Extract input image features """
        feats = []
        _ = feature_extractor.forward_features(img)
        for feat in feature_extractor.feat_maps:
            bsz, hw, c = feat.size()
            h = int(hw ** 0.5)
            feat = feat.view(bsz, h, h, c).permute(0, 3, 1, 2).contiguous()
            feats.append(feat)

        return feats

    def predict_mask_nshot(self, batch, nshot):
        r""" n-shot inference """
        query_img = batch['query_img']
        support_imgs = batch['support_imgs']
        support_masks = batch['support_masks']

        if nshot == 1:
            logit_mask = self(query_img, support_imgs[:, 0], support_masks[:, 0])
        else:
            with torch.no_grad():
                query_feats = self.extract_feats(query_img)
                n_support_feats = []
                for k in range(nshot):
                    support_feats = self.extract_feats(support_imgs[:, k])
                    n_support_feats.append(support_feats)
            logit_mask = self.model(query_feats, n_support_feats, support_masks.clone(), nshot)

        if self.use_original_imgsize:
            org_qry_imsize = tuple([batch['org_query_imsize'][1].item(), batch['org_query_imsize'][0].item()])
            logit_mask = F.interpolate(logit_mask, org_qry_imsize, mode='bilinear', align_corners=True)
        else:
            logit_mask = F.interpolate(logit_mask, support_imgs[0].size()[2:], mode='bilinear', align_corners=True)

        return logit_mask.argmax(dim=1)
    
    def my_predict_mask_nshot(self, query_feats, support_feats, support_mask):
        r""" n-shot inference """
       
        logit_mask = self(query_feats, support_feats, support_mask)
        if self.use_original_imgsize:
            org_qry_imsize = tuple([480, 480])
            logit_mask = F.interpolate(logit_mask, org_qry_imsize, mode='bilinear', align_corners=True)

        return logit_mask # .argmax(dim=1)

    def compute_objective(self, logit_mask, gt_mask):
        bsz = logit_mask.size(0)
        logit_mask = logit_mask.view(bsz, 2, -1)[:,1,:]-logit_mask.view(bsz, 2, -1)[:,0,:]
        gt_mask = gt_mask.view(bsz, -1)
        loss_bce = self.bce_with_logits_loss(logit_mask, gt_mask)
        loss_dice = dice_loss(logit_mask, gt_mask, bsz)
        return loss_bce +loss_dice
    
    def compute_objective_with_region(self, logit_mask, gt_mask, region):
        bsz = logit_mask.size(0)
        logit_mask = logit_mask.view(bsz, 2, -1)[:,1,:]-logit_mask.view(bsz, 2, -1)[:,0,:]
        gt_mask = gt_mask.view(bsz, -1)
        region = region.view(bsz,-1)
        loss_bce = self.bce_with_logits_loss(logit_mask, gt_mask)
        # print('bce', loss_bce)
        loss_dice = dice_loss(logit_mask, gt_mask, bsz)
        loss_region = region_loss(logit_mask, gt_mask, region, bsz)
        return loss_bce +loss_dice, loss_region
    
    # def compute_objective_with_weighted_contrastive_region(self, logit_mask, gt_mask, pos_region, neg_region, neg_weights):
    def compute_objective_with_weighted_contrastive_region(self, logit_mask, gt_mask, pos_region, neg_region):

        # assume 2 negs
        bsz = logit_mask.size(0)
        logit_mask = logit_mask.view(bsz, 2, -1)[:,1,:]-logit_mask.view(bsz, 2, -1)[:,0,:]
        gt_mask = gt_mask.view(bsz, -1)
        loss_bce = self.bce_with_logits_loss(logit_mask, gt_mask)
        loss_dice = dice_loss(logit_mask, gt_mask, bsz)

        loss_pos_region = region_loss(logit_mask, gt_mask, pos_region, bsz)
        loss_neg_region = negative_region_loss(logit_mask, neg_region, bsz)
        return loss_bce +loss_dice, loss_pos_region, loss_neg_region
    
    def compute_objective_with_region_and_object_loss(self, logit_mask, gt_mask, region):

        bsz = logit_mask.size(0)
        logit_mask = logit_mask.view(bsz, 2, -1)[:,1,:]-logit_mask.view(bsz, 2, -1)[:,0,:]
        gt_mask = gt_mask.view(bsz, -1)
        loss_bce = self.bce_with_logits_loss(logit_mask, gt_mask)
        # weights
        weights = torch.ones_like(gt_mask).to(gt_mask.device)
        weights = torch.where(gt_mask == 1, weights * 10, weights)
        loss_bce = torch.mean(weights * loss_bce)
        loss_dice = dice_loss(logit_mask, gt_mask, bsz)
        loss_region = region_loss(logit_mask, gt_mask, region, bsz)
        # loss_neg_region = negative_region_loss(logit_mask, region, bsz)
        size_obj_loss, loc_obj_loss = region_object_loss(logit_mask, gt_mask, region, bsz)
        return loss_bce +loss_dice, loss_region,size_obj_loss,loc_obj_loss
    

    def compute_rounding_region_loss(self, logit_mask, query_mask, region, theta=1.0):
        bsz = logit_mask.size(0)
        logit_mask = logit_mask.view(bsz, 2, -1)[:,1,:]-logit_mask.view(bsz, 2, -1)[:,0,:]
        query_mask = query_mask.view(bsz, -1)
        loss_region = rounding_region_loss(logit_mask, query_mask, region, bsz, theta)
        return loss_region
    
    def compute_approx_region_obj_loss(self, logit_mask, gt_mask, region):
        bsz = logit_mask.size(0)
        logit_mask = logit_mask.view(bsz, 2, -1)[:,1,:]-logit_mask.view(bsz, 2, -1)[:,0,:]
        gt_mask = gt_mask.view(bsz, -1)
        loss_region = region_loss(logit_mask, gt_mask, region, bsz)
        size_obj_loss, loc_obj_loss = region_object_loss(logit_mask, gt_mask, region, bsz)
        return loss_region, size_obj_loss, loc_obj_loss


    def cycle_consistency_contrastive_loss_with_dice(
        self,
        pred_ego,  # (K, 1, H, W) predicted masks for ego objects
        pred_exo,  # (K, 1, H, W) predicted masks for exo objects
        gnd_ego,   # (K, 1, H, W) ground-truth masks for ego objects
        gnd_exo,   # (K, 1, H, W) ground-truth masks for exo objects
        alpha=1.0,
    ):
        bsz = pred_ego.size(0)
        pred_ego = pred_ego.view(bsz, 2, -1)[:,1,:]-pred_ego.view(bsz, 2, -1)[:,0,:]
        pred_exo = pred_exo.view(bsz, 2, -1)[:,1,:]-pred_exo.view(bsz, 2, -1)[:,0,:]

        # 1) DiceExo[i,j] = Dice( pred_exo[i], gnd_exo[j] )
        dice_exo = vectorized_dice_coefficient(pred_exo, gnd_exo)
        # 2) DiceEgo[i,j] = Dice( pred_ego[i], gnd_ego[j] )
        dice_ego = vectorized_dice_coefficient(pred_ego, gnd_ego)

        # We want c_{ij} = DiceExo[i,j] + DiceEgo[j,i].
        # That second term is effectively dice_ego^T: dice_ego[j,i].
        C = dice_exo + dice_ego.transpose(0, 1)

        # Optionally scale up (inverse temperature).
        logits = alpha * C  # shape (K, K)

        # For each row i, the correct column is i (i.e. "same object" index).
        target = torch.arange(logits.shape[0], device=logits.device)
        
        # Standard row-wise cross-entropy classification.
        loss = F.cross_entropy(logits, target)
        return loss

    def one_side_consistency_contrastive_loss_with_dice(
        self,
        pred,  # (K, 2, H, W) predicted masks for ego objects
        gnd,   # (K, 1, H, W) ground-truth masks for exo objects
        alpha=1.0,
    ):
        bsz = pred.size(0)
        pred = pred.view(bsz, 2, -1)[:,1,:]-pred.view(bsz, 2, -1)[:,0,:]

        # 1) DiceExo[i,j] = Dice( pred_exo[i], gnd_exo[j] )
        dice = vectorized_dice_coefficient(pred, gnd)

        # We want c_{ij} = DiceExo[i,j] + DiceEgo[j,i].
        # That second term is effectively dice_ego^T: dice_ego[j,i].

        # Optionally scale up (inverse temperature).
        logits = alpha * dice  # shape (K, K)

        # For each row i, the correct column is i (i.e. "same object" index).
        target = torch.arange(logits.shape[0], device=logits.device)
        
        # Standard row-wise cross-entropy classification.
        loss = F.cross_entropy(logits, target)
        return loss

    def train_mode(self):
        self.train()
        # self.feature_extractor.eval()


class DCAMA_model(nn.Module):
    def __init__(self, in_channels, stack_ids):
        super(DCAMA_model, self).__init__()

        self.stack_ids = stack_ids

        # DCAMA blocks
        self.DCAMA_blocks = nn.ModuleList()
        self.pe = nn.ModuleList()
        for inch in in_channels[1:]:
            self.DCAMA_blocks.append(MultiHeadedAttention(h=8, d_model=inch, dropout=0.5))
            self.pe.append(PositionalEncoding(d_model=inch, dropout=0.5))

        outch1, outch2, outch3 = 16, 64, 128

        # conv blocks
        self.conv1 = self.build_conv_block(stack_ids[3]-stack_ids[2], [outch1, outch2, outch3], [3, 3, 3], [1, 1, 1]) # 1/32
        self.conv2 = self.build_conv_block(stack_ids[2]-stack_ids[1], [outch1, outch2, outch3], [5, 3, 3], [1, 1, 1]) # 1/16
        self.conv3 = self.build_conv_block(stack_ids[1]-stack_ids[0], [outch1, outch2, outch3], [5, 5, 3], [1, 1, 1]) # 1/8

        self.conv4 = self.build_conv_block(outch3, [outch3, outch3, outch3], [3, 3, 3], [1, 1, 1]) # 1/32 + 1/16
        self.conv5 = self.build_conv_block(outch3, [outch3, outch3, outch3], [3, 3, 3], [1, 1, 1]) # 1/16 + 1/8

        # mixer blocks
        self.mixer1 = nn.Sequential(nn.Conv2d(outch3+2*in_channels[1]+2*in_channels[0], outch3, (3, 3), padding=(1, 1), bias=True),
                                      nn.ReLU(),
                                      nn.Conv2d(outch3, outch2, (3, 3), padding=(1, 1), bias=True),
                                      nn.ReLU())

        self.mixer2 = nn.Sequential(nn.Conv2d(outch2, outch2, (3, 3), padding=(1, 1), bias=True),
                                      nn.ReLU(),
                                      nn.Conv2d(outch2, outch1, (3, 3), padding=(1, 1), bias=True),
                                      nn.ReLU())

        self.mixer3 = nn.Sequential(nn.Conv2d(outch1, outch1, (3, 3), padding=(1, 1), bias=True),
                                      nn.ReLU(),
                                      nn.Conv2d(outch1, 2, (3, 3), padding=(1, 1), bias=True))

    def forward(self, query_feats, support_feats, support_mask, nshot=1):
        coarse_masks = []
        for idx, query_feat in enumerate(query_feats):
            # 1/4 scale feature only used in skip connect
            if idx < self.stack_ids[0]: continue

            bsz, ch, ha, wa = query_feat.size()

            # reshape the input feature and mask
            query = query_feat.view(bsz, ch, -1).permute(0, 2, 1).contiguous()
            if nshot == 1:
                support_feat = support_feats[idx]
                mask = F.interpolate(support_mask.unsqueeze(1).float(), support_feat.size()[2:], mode='bilinear',
                                     align_corners=True).view(support_feat.size()[0], -1)
                support_feat = support_feat.view(support_feat.size()[0], support_feat.size()[1], -1).permute(0, 2, 1).contiguous()
            else:
                support_feat = torch.stack([support_feats[k][idx] for k in range(nshot)])
                support_feat = support_feat.view(-1, ch, ha * wa).permute(0, 2, 1).contiguous()
                mask = torch.stack([F.interpolate(k.unsqueeze(1).float(), (ha, wa), mode='bilinear', align_corners=True)
                                    for k in support_mask])
                mask = mask.view(bsz, -1)

            # DCAMA blocks forward
            if idx < self.stack_ids[1]:
                coarse_mask = self.DCAMA_blocks[0](self.pe[0](query), self.pe[0](support_feat), mask)
            elif idx < self.stack_ids[2]:
                coarse_mask = self.DCAMA_blocks[1](self.pe[1](query), self.pe[1](support_feat), mask)
            else:
                coarse_mask = self.DCAMA_blocks[2](self.pe[2](query), self.pe[2](support_feat), mask)
            coarse_masks.append(coarse_mask.permute(0, 2, 1).contiguous().view(bsz, 1, ha, wa))

        # multi-scale conv blocks forward
        bsz, ch, ha, wa = coarse_masks[self.stack_ids[3]-1-self.stack_ids[0]].size()
        coarse_masks1 = torch.stack(coarse_masks[self.stack_ids[2]-self.stack_ids[0]:self.stack_ids[3]-self.stack_ids[0]]).transpose(0, 1).contiguous().view(bsz, -1, ha, wa)
        bsz, ch, ha, wa = coarse_masks[self.stack_ids[2]-1-self.stack_ids[0]].size()
        coarse_masks2 = torch.stack(coarse_masks[self.stack_ids[1]-self.stack_ids[0]:self.stack_ids[2]-self.stack_ids[0]]).transpose(0, 1).contiguous().view(bsz, -1, ha, wa)
        bsz, ch, ha, wa = coarse_masks[self.stack_ids[1]-1-self.stack_ids[0]].size()
        coarse_masks3 = torch.stack(coarse_masks[0:self.stack_ids[1]-self.stack_ids[0]]).transpose(0, 1).contiguous().view(bsz, -1, ha, wa)

        coarse_masks1 = self.conv1(coarse_masks1)
        coarse_masks2 = self.conv2(coarse_masks2)
        coarse_masks3 = self.conv3(coarse_masks3)

        # multi-scale cascade (pixel-wise addition)
        coarse_masks1 = F.interpolate(coarse_masks1, coarse_masks2.size()[-2:], mode='bilinear', align_corners=True)
        mix = coarse_masks1 + coarse_masks2
        mix = self.conv4(mix)

        mix = F.interpolate(mix, coarse_masks3.size()[-2:], mode='bilinear', align_corners=True)
        mix = mix + coarse_masks3
        mix = self.conv5(mix)

        # skip connect 1/8 and 1/4 features (concatenation)
        if nshot == 1:
            support_feat = support_feats[self.stack_ids[1] - 1]
        else:
            support_feat = torch.stack([support_feats[k][self.stack_ids[1] - 1] for k in range(nshot)]).max(dim=0).values
        mix = torch.cat((mix, query_feats[self.stack_ids[1] - 1], support_feat), 1)

        upsample_size = (mix.size(-1) * 2,) * 2
        mix = F.interpolate(mix, upsample_size, mode='bilinear', align_corners=True)
        if nshot == 1:
            support_feat = support_feats[self.stack_ids[0] - 1]
        else:
            support_feat = torch.stack([support_feats[k][self.stack_ids[0] - 1] for k in range(nshot)]).max(dim=0).values
        mix = torch.cat((mix, query_feats[self.stack_ids[0] - 1], support_feat), 1)

        # mixer blocks forward
        out = self.mixer1(mix)
        upsample_size = (out.size(-1) * 2,) * 2
        out = F.interpolate(out, upsample_size, mode='bilinear', align_corners=True)
        out = self.mixer2(out)
        upsample_size = (out.size(-1) * 2,) * 2
        out = F.interpolate(out, upsample_size, mode='bilinear', align_corners=True)
        logit_mask = self.mixer3(out)

        # final -- added by yuhao
        logit_mask = F.interpolate(logit_mask, (480,480), mode='bilinear', align_corners=True)

        return logit_mask

    def build_conv_block(self, in_channel, out_channels, kernel_sizes, spt_strides, group=4):
        r""" bulid conv blocks """
        assert len(out_channels) == len(kernel_sizes) == len(spt_strides)

        building_block_layers = []
        for idx, (outch, ksz, stride) in enumerate(zip(out_channels, kernel_sizes, spt_strides)):
            inch = in_channel if idx == 0 else out_channels[idx - 1]
            pad = ksz // 2

            building_block_layers.append(nn.Conv2d(in_channels=inch, out_channels=outch,
                                                   kernel_size=ksz, stride=stride, padding=pad))
            building_block_layers.append(nn.GroupNorm(group, outch))
            building_block_layers.append(nn.ReLU(inplace=True))

        return nn.Sequential(*building_block_layers)

