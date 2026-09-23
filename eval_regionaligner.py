r"""
RegionAligner -- evaluation entry point.

Reports IoU, Location Score and Contour Accuracy for both directions
(ego query -> exo, exo query -> ego) on the Ego-Exo4D v2 validation set.
"""
import torch.optim as optim
import torch.nn as nn
import torch

from model.DCAMA_backbone_outside import DCAMA_noback

from common.config import parse_opts
from common import utils
from regionaligner_train_dataset import ImageEgoExo4DRelationMaskOnly
from regionaligner_eval_dataset import EgoExo4DRelationMaskOnly

from torch.utils.data import  DataLoader
import torch.nn.functional as F
from torch.utils.data.distributed import DistributedSampler
import time
from contour_acc import *
from model.base.swin_transformer import SwinTransformer
from model.TextVisualAligner import MultiScaleTextFuser # MLPTextVisualAligner



def my_eval(model, dataloader, feature_extractor, text_fuser, training):
    r""" Train """

    # Force randomness during training / freeze randomness during testing
    # utils.fix_randseed(None) if training else utils.fix_randseed(0)

    time_e_s=time.time()
    exo_iou=0
    exo_f=0
    ego_iou=0
    ego_f=0
    new_ego_dis=0
    new_exo_dis=0

    new_ego_mask_box_dis=0
    new_exo_mask_box_dis=0
    new_exo_iou=0
    new_ego_iou=0
    new_exo_f=0
    new_ego_f=0
    
    ego_pred_size=0
    exo_pred_size=0
    ego_size=0
    exo_size=0
   
    for idx, batch in enumerate(dataloader):
        ego_frame, exo_frame, ego_mask, exo_mask, ego_class, exo_class,\
              region_ego, region_exo,ego_txt_feat,exo_txt_feat\
            =batch
        ego_frame, exo_frame, ego_mask, exo_mask,region_ego,region_exo,\
            ego_txt_feat, exo_txt_feat = \
            ego_frame.cuda(), exo_frame.cuda(), ego_mask.cuda(), exo_mask.cuda(),\
            region_ego.cuda(),region_exo.cuda(), ego_txt_feat.cuda(), exo_txt_feat.cuda()
        
        # # remove empty
        # valid_object_mask = (ego_mask.sum(dim=(2, 3)) > 0) & (exo_mask.sum(dim=(2, 3)) > 0)
        # if valid_object_mask.sum(dim=1).min() == 0:  # Ensures at least one object per batch
        #     # print(f"Skipping batch {idx+1} due to all empty masks")
        #     continue
        # ego_mask = ego_mask[valid_object_mask].view(ego_mask.shape[0], -1, *ego_mask.shape[2:])  # (B, valid_objects, H, W)
        # exo_mask = exo_mask[valid_object_mask].view(exo_mask.shape[0], -1, *exo_mask.shape[2:])
        # region_ego = region_ego[valid_object_mask].view(region_ego.shape[0], -1, *region_ego.shape[2:])
        # region_exo = region_exo[valid_object_mask].view(region_exo.shape[0], -1, *region_exo.shape[2:])



        # 1. forward pass
        ego_frame_resized=F.interpolate(ego_frame, (384,384), mode='nearest')
        exo_frame_resized=F.interpolate(exo_frame, (384,384), mode='nearest')
        ego_frame_feats=model.module.extract_feats(feature_extractor, ego_frame_resized)
        exo_frame_feats=model.module.extract_feats(feature_extractor, exo_frame_resized)

        ego_frame_feats = text_fuser(ego_frame_feats, ego_txt_feat)
        exo_frame_feats = text_fuser(exo_frame_feats, exo_txt_feat)
        # ego->exo
        # use mask out exo region
        ego_support_masks=F.interpolate(ego_mask, (384,384), mode='nearest')
        ego_support_masks=torch.squeeze(ego_support_masks,dim=1)
        exo_logit_masks = model.module.my_predict_mask_nshot(query_feats=exo_frame_feats, 
                                support_feats=ego_frame_feats,
                                support_mask=ego_support_masks)
        # print('exo_logit_masks', exo_logit_masks.shape)
        exo_pred_mask=exo_logit_masks.argmax(dim=1)
        # print('exo_pred_mask', exo_pred_mask.shape)
       
        # size
        exo_pred_size=exo_pred_size+exo_pred_mask.sum().item()
        exo_size=exo_size+exo_mask.sum().item()
        # new measure
        exo_pred_mask=exo_pred_mask.detach().cpu().long().numpy()
        # print('exo_pred_mask_np', exo_pred_mask.shape)
        exo_mask_copy=exo_mask.squeeze(dim=1).detach().cpu().long().numpy()
        exo_evals=db_eval(exo_mask_copy, exo_pred_mask)
        new_exo_iou=new_exo_iou+np.mean(exo_evals['J'])
        new_exo_f=new_exo_f+np.mean(exo_evals['F'])
        new_exo_dis=new_exo_dis+eval_mask_centers(exo_mask_copy, exo_pred_mask)
        new_exo_mask_box_dis=new_exo_mask_box_dis+eval_mask_box_centers(exo_mask_copy, exo_pred_mask)

        # exo-> ego
        exo_support_masks=F.interpolate(exo_mask, (384,384), mode='nearest')
        exo_support_masks=torch.squeeze(exo_support_masks,dim=1)
        ego_logit_masks = model.module.my_predict_mask_nshot(query_feats=ego_frame_feats, 
                                support_feats=exo_frame_feats,
                                support_mask=exo_support_masks)
        # print('ego_logit_masks', ego_logit_masks.shape)
        ego_pred_mask=ego_logit_masks.argmax(dim=1)
        # print('ego_pred_mask', ego_pred_mask.shape)
        
        # size
        ego_pred_size=ego_pred_size+ego_pred_mask.sum().item()
        ego_size=ego_size+ego_mask.sum().item()

        # new measure
        ego_pred_mask=ego_pred_mask.detach().cpu().squeeze(dim=1).long().numpy()
        # print('ego_pred_mask_np', ego_pred_mask.shape)
        ego_mask_copy=ego_mask.squeeze(dim=1).detach().cpu().long().numpy()
        ego_evals=db_eval(ego_mask_copy, ego_pred_mask)
        new_ego_iou=new_ego_iou+np.mean(ego_evals['J'])
        new_ego_f=new_ego_f+np.mean(ego_evals['F'])
        new_ego_dis=new_ego_dis+eval_mask_centers(ego_mask_copy, ego_pred_mask)
        new_ego_mask_box_dis=new_ego_mask_box_dis+eval_mask_box_centers(ego_mask_copy, ego_pred_mask)


    exo_iou= round(exo_iou/(idx+1),4)
    ego_iou= round(ego_iou/(idx+1),4)
    exo_f= round(exo_f/(idx+1),4)
    ego_f= round(ego_f/(idx+1),4)

    new_exo_iou= round(new_exo_iou/(idx+1),4)
    new_ego_iou= round(new_ego_iou/(idx+1),4)
    new_exo_f= round(new_exo_f/(idx+1),4)
    new_ego_f= round(new_ego_f/(idx+1),4)

    new_ego_mask_box_dis= round(new_ego_mask_box_dis/(idx+1),4)
    new_exo_mask_box_dis= round(new_exo_mask_box_dis/(idx+1),4)


    ego_pred_size=ego_pred_size/args.bsz/(480*480)*100
    ego_size=ego_size/args.bsz/(480*480)*100
    exo_pred_size=exo_pred_size/args.bsz/(480*480)*100
    exo_size=exo_size/args.bsz/(480*480)*100
    ego_pred_size= round(ego_pred_size/(idx+1),4)
    ego_size= round(ego_size/(idx+1),4)
    exo_pred_size= round(exo_pred_size/(idx+1),4)
    exo_size= round(exo_size/(idx+1),4)

    print("new [exo_iou, exo_f, ego_iou, ego_f]", [new_exo_iou, new_exo_f, new_ego_iou, new_ego_f])
    print("[exo size, exo pred size, ego size, ego pred size] ", [exo_size, exo_pred_size, ego_size, ego_pred_size])
    print("mask [exo_dis, ego_dis], mask_box [exo_dis, ego_dis]", [new_exo_dis, new_ego_dis], [new_exo_mask_box_dis, new_ego_mask_box_dis])

    return None




if __name__ == '__main__':

    # Arguments parsing
    args = parse_opts()


    # Model initialization
    model = DCAMA_noback(args.backbone, args.feature_extractor_path, True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    params = model.state_dict()

    state_dict = torch.load(args.load)
    
    # remove backbone 
    layers_to_remove = []
    for key in list(state_dict.keys()):
        if "backbone" in key:
            layers_to_remove.append(key)
    for key in layers_to_remove:
        del state_dict[key]
    



    # # print(type(state_dict))
    for k1, k2 in zip(list(state_dict.keys()), params.keys()):
        state_dict[k2] = state_dict.pop(k1)
    model.load_state_dict(state_dict,strict=True)
    text_fuser = MultiScaleTextFuser().to(device)
    if args.text_fuser_path is not None:
        text_fuser_state_dict = torch.load(args.text_fuser_path, )
        text_fuser_state_dict = {k.replace("module.", ""): v for k, v in text_fuser_state_dict.items()}
        text_fuser.load_state_dict(text_fuser_state_dict, strict=True)

    model = nn.DataParallel(model)


    text_fuser = nn.DataParallel(text_fuser)
    # load backbone
    feature_extractor = SwinTransformer(img_size=384, patch_size=4, window_size=12, embed_dim=128,
                                            depths=[2, 2, 18, 2], num_heads=[4, 8, 16, 32]).to(device)
    feature_extractor.load_state_dict(torch.load(args.feature_extractor_path)['model'])
    feature_extractor.eval()
    model.eval()
    text_fuser.eval()

    tst_testing_dataset=EgoExo4DRelationMaskOnly('all',mode='test',step=1)
    # tst_testing_sampler = DistributedSampler(tst_testing_dataset)
    dataloader_tst_testing = DataLoader(tst_testing_dataset, batch_size=args.bsz,num_workers=args.nworker,pin_memory=True)

    with torch.no_grad():
        print('evaluating on testing...')
        my_eval(model, dataloader_tst_testing, feature_extractor, text_fuser, training=False)
  