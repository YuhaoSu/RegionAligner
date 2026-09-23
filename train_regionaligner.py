r"""
RegionAligner -- supervised training entry point.

  Su & Elhamifar, "RegionAligner: Bridging Ego-Exo Views for Object
  Correspondence via Unified Text-Visual Learning", WACV 2026.

Trains the DCAMA correspondence backbone together with the cross-attention
text-visual fuser under the three-level region-guided supervision
(L_mask + L_reg + L_obj + L_cont). See README for the exact launch command.
"""
import os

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


def adjust_learning_rate(optimizer, epoch, base_lr, decay_factor=0.2, decay_epochs=[10, 15, 20, 25]):
    """
    Adjusts the learning rate based on the epoch.
    
    Args:
        optimizer: PyTorch optimizer.
        epoch: Current epoch.
        base_lr: Initial learning rate.
        decay_factor: Factor to multiply the LR when decaying (default: 0.1).
        decay_epochs: List of epochs where LR should decay.
    """
    # Compute the new LR: Apply decay if epoch is in decay_epochs
    new_lr = base_lr * (decay_factor ** sum(epoch >= e for e in decay_epochs))

    # Apply new LR to all parameter groups
    for param_group in optimizer.param_groups:
        param_group['lr'] = new_lr

    print(f"Epoch {epoch}: Adjusted learning rate to {new_lr:.6f}")


def get_max_grad_norm(models, norm_type=2):
    """
    Computes the maximum gradient norm across multiple models (e.g., segmentation model + text fuser).
    
    Args:
        models (list): List of models (e.g., [model.module, text_fuser.module]).
        norm_type (int): Norm type for gradient norm computation (default: 2).
    
    Returns:
        float: Maximum gradient norm across all parameters.
    """
    max_norm = 0
    for model in models:  # Iterate through all models
        for param in model.parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(norm_type).item()
                max_norm = max(max_norm, param_norm)
    return max_norm


def train(epoch, model, dataloader, optimizer, feature_extractor, text_fuser, training):
    r""" Train """

    # Force randomness during training / freeze randomness during testing
    utils.fix_randseed(None) if training else utils.fix_randseed(0)
    model.module.train_mode() if training else model.module.eval()
    text_fuser.module.train() if training else text_fuser.module.eval()

    time_e_s=time.time()
    avg_region_loss=0
    avg_mask_loss=0
    avg_size_loss=0
    avg_loc_loss=0
    avg_ccc_loss=0
    avg_ccc_batch_count=0
    avg_max_norm=0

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
              region_ego, region_exo, ego_txt_feat,exo_txt_feat=\
            batch['ego_frame'], batch['exo_frame'], batch['ego_mask'], batch['exo_mask'],\
                batch['ego_class'], batch['exo_class'], batch['region_ego'],\
                      batch['region_exo'], batch['ego_txt_feat'], batch['exo_txt_feat']
        ego_frame, exo_frame, ego_mask, exo_mask,\
            region_ego,region_exo,ego_txt_feat,exo_txt_feat = \
            ego_frame.cuda(), exo_frame.cuda(), ego_mask.cuda(), exo_mask.cuda(),\
            region_ego.cuda(),region_exo.cuda(),ego_txt_feat.cuda(),exo_txt_feat.cuda()
        
        valid_object_mask = (ego_mask.sum(dim=(2, 3)) > 0) & (exo_mask.sum(dim=(2, 3)) > 0)

        if valid_object_mask.sum(dim=1).min() == 0:  # Ensures at least one object per batch
            # print(f"Skipping batch {idx+1} due to all empty masks")
            continue
        ego_mask = ego_mask[valid_object_mask].view(ego_mask.shape[0], -1, *ego_mask.shape[2:])  # (B, valid_objects, H, W)
        exo_mask = exo_mask[valid_object_mask].view(exo_mask.shape[0], -1, *exo_mask.shape[2:])
        region_ego = region_ego[valid_object_mask].view(region_ego.shape[0], -1, *region_ego.shape[2:])
        region_exo = region_exo[valid_object_mask].view(region_exo.shape[0], -1, *region_exo.shape[2:])


        # 1. forward pass
        # expand frame and text to match number of masks
        ego_frame=ego_frame.expand(ego_mask.size()[1],-1,-1,-1)
        exo_frame=exo_frame.expand(ego_mask.size()[1],-1,-1,-1)
        # need to double check
        ego_txt_feat=ego_txt_feat.expand(ego_mask.size()[1],-1,-1)
        exo_txt_feat=exo_txt_feat.expand(ego_mask.size()[1],-1,-1)
        # reshape masks and regions
        ego_mask=ego_mask.squeeze(dim=0).unsqueeze(dim=1)
        exo_mask=exo_mask.squeeze(dim=0).unsqueeze(dim=1)
        region_ego=region_ego.squeeze(dim=0).unsqueeze(dim=1)
        region_exo=region_exo.squeeze(dim=0).unsqueeze(dim=1)
        
        # extract features
        ego_frame_resized=F.interpolate(ego_frame, (384,384), mode='nearest')
        exo_frame_resized=F.interpolate(exo_frame, (384,384), mode='nearest')
        ego_frame_feats=model.module.extract_feats(feature_extractor, ego_frame_resized)
        exo_frame_feats=model.module.extract_feats(feature_extractor, exo_frame_resized)

        # fusion text
        ego_frame_feats = text_fuser(ego_frame_feats, ego_txt_feat)
        exo_frame_feats = text_fuser(exo_frame_feats, exo_txt_feat)

        # ego->exo
        # use mask out exo region
        ego_support_masks=F.interpolate(ego_mask, (384,384), mode='nearest')
        ego_support_masks=torch.squeeze(ego_support_masks,dim=1)
        exo_logit_mask = model(query_feats=exo_frame_feats, support_feats=ego_frame_feats,
                                support_mask=ego_support_masks)
        
        # exo-> ego
        exo_support_masks=F.interpolate(exo_mask, (384,384), mode='nearest')
        exo_support_masks=torch.squeeze(exo_support_masks,dim=1)
        ego_logit_mask = model(query_feats=ego_frame_feats, support_feats=exo_frame_feats, 
                               support_mask=exo_support_masks)

        exo_mask_loss, exo_region_loss, exo_size_obj_loss, exo_loc_obj_loss = \
            model.module.compute_objective_with_region_and_object_loss(exo_logit_mask, exo_mask, region_exo)
        ego_mask_loss, ego_region_loss, ego_size_obj_loss, ego_loc_obj_loss = \
            model.module.compute_objective_with_region_and_object_loss(ego_logit_mask, ego_mask, region_ego)
        
        if epoch <=14:
            loss=exo_mask_loss+ego_mask_loss +exo_region_loss+ego_region_loss
        else:
            loss=exo_mask_loss+ego_mask_loss +exo_region_loss+ego_region_loss +\
             exo_size_obj_loss+ego_size_obj_loss+exo_loc_obj_loss+ego_loc_obj_loss

        if exo_logit_mask.size()[0]>1:
            ccc_loss=model.module.cycle_consistency_contrastive_loss_with_dice(ego_logit_mask, exo_logit_mask, ego_mask, exo_mask)
            loss=loss+ccc_loss
            avg_ccc_loss=avg_ccc_loss+ccc_loss.item()
            avg_ccc_batch_count=avg_ccc_batch_count+1
        

        avg_mask_loss=avg_mask_loss+exo_mask_loss.item()+ego_mask_loss.item()
        avg_region_loss=avg_region_loss+exo_region_loss.item()+ego_region_loss.item()
        avg_size_loss=avg_size_loss+exo_size_obj_loss.item()+ego_size_obj_loss.item()
        avg_loc_loss=avg_loc_loss+exo_loc_obj_loss.item()+ego_loc_obj_loss.item()

        if torch.isnan(loss).any() or torch.isinf(loss).any():
            print(f" NaN detected in loss at batch {idx+1}, skipping batch")
            print('rank', args.local_rank, 
                'exo_mask_loss', exo_mask_loss.item(), 
                  'ego_mask_loss', ego_mask_loss.item(),
                  'exo_region_loss', exo_region_loss.item(),
                    'ego_region_loss', ego_region_loss.item(),
                    'exo_size_obj_loss', exo_size_obj_loss.item(),
                    'ego_size_obj_loss', ego_size_obj_loss.item(),
                    'exo_loc_obj_loss', exo_loc_obj_loss.item(),
                    'ego_loc_obj_loss', ego_loc_obj_loss.item(),)
            if exo_logit_mask.size()[0]>1: 
                print('ccc loss', ccc_loss.item())
            print("ego mask input", ego_mask.size(),
                    "exo mask input", exo_mask.size(),
                    "ego region input", region_ego.size(),
                    "exo region input", region_exo.size(),
                    "ego frame input", ego_frame.size(),
                    "exo frame input", exo_frame.size(),
                    "ego txt input", ego_txt_feat.size(),
                    "exo txt input", exo_txt_feat.size(),
                    "ego support masks", ego_support_masks.size(),
                    "exo support masks", exo_support_masks.size(),
                    "ego logit mask", ego_logit_mask.size(),
                    "exo logit mask", exo_logit_mask.size())
            continue

        if training:
            optimizer.zero_grad()
            loss.backward()  
            max_grad_norm = get_max_grad_norm([model.module, text_fuser.module])
            avg_max_norm += max_grad_norm
            torch.nn.utils.clip_grad_norm_(
                list(model.module.parameters()) + list(text_fuser.module.parameters()), max_norm=5.0
            )
            optimizer.step()


        time_b_e=time.time()
        time_used=(time_b_e-time_e_s)/(idx+1)
        if args.local_rank == 0 and (idx+1) % 1000==0:
            if training:
                print('rank 0 finished',idx+1, 
                    'batches, avg batch time:', round(time_used, 3),
                    "avg batch mask loss:", round(avg_mask_loss/(idx+1),3),
                    "avg batch region loss:", round(avg_region_loss/(idx+1),3),
                    "avg batch size loss:", round(avg_size_loss/(idx+1),3),
                    "avg batch loc loss:", round(avg_loc_loss/(idx+1),3),
                    'avg max norm', round(avg_max_norm/(idx+1),3),
                    'avg ccc loss', round(avg_ccc_loss/(avg_ccc_batch_count+1),3),
                    # "avg back:", round(avg_back_time/(idx+1),3),

                    # "avg batch neg region loss:", round(avg_neg_loss/(idx+1),3),

                    )
            
        if not training:
            ego_pred_mask = ego_logit_mask.argmax(dim=1)
            # size
            ego_pred_size=ego_pred_size+ego_pred_mask.sum().item()
            ego_size=ego_size+ego_mask.sum().item()
            # new measure
            ego_pred_mask=ego_pred_mask.detach().cpu().squeeze(dim=1).long().numpy()
            ego_mask_copy=ego_mask.squeeze(dim=1).detach().cpu().long().numpy()
            ego_evals=db_eval(ego_mask_copy, ego_pred_mask)
            new_ego_iou=new_ego_iou+np.mean(ego_evals['J'])
            new_ego_f=new_ego_f+np.mean(ego_evals['F'])

            exo_pred_mask = exo_logit_mask.argmax(dim=1)
            # size
            exo_pred_size=exo_pred_size+exo_pred_mask.sum().item()
            exo_size=exo_size+exo_mask.sum().item()
            # new measure
            exo_pred_mask=exo_pred_mask.detach().cpu().long().numpy()
            exo_mask_copy=exo_mask.squeeze(dim=1).detach().cpu().long().numpy()
            exo_evals=db_eval(exo_mask_copy, exo_pred_mask)
            new_exo_iou=new_exo_iou+np.mean(exo_evals['J'])
            new_exo_f=new_exo_f+np.mean(exo_evals['F'])

    if training == False:

        new_exo_iou= round(new_exo_iou/(idx+1),4)
        new_ego_iou= round(new_ego_iou/(idx+1),4)
        new_exo_f= round(new_exo_f/(idx+1),4)
        new_ego_f= round(new_ego_f/(idx+1),4)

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
        print(
            'batches, avg batch time:', round(time_used, 3),
            "avg batch mask loss:", round(avg_mask_loss/(idx+1),3),
            "avg batch region loss:", round(avg_region_loss/(idx+1),3),
            "avg batch size loss:", round(avg_size_loss/(idx+1),3),
            "avg batch loc loss:", round(avg_loc_loss/(idx+1),3),
            # "avg back:", round(avg_back_time/(idx+1),3),
            # "avg batch neg region loss:", round(avg_neg_loss/(idx+1),3),
            )
    return loss.item()



def my_eval(model, dataloader, feature_extractor, text_fuser, training):
    r""" Train """

    # Force randomness during training / freeze randomness during testing
    utils.fix_randseed(None) if training else utils.fix_randseed(0)
    model.module.train_mode() if training else model.module.eval()
    text_fuser.module.train() if training else text_fuser.module.eval()

    time_e_s=time.time()
    exo_iou=0
    exo_f=0
    ego_iou=0
    ego_f=0
    avg_ccc_loss=0
    avg_ccc_batch_count=0

    new_exo_iou=0
    new_ego_iou=0
    new_exo_f=0
    new_ego_f=0
    
    ego_pred_size=0
    exo_pred_size=0
    ego_size=0
    exo_size=0
    avg_mask_loss=0
    avg_size_loss=0
    avg_loc_loss=0
    for idx, batch in enumerate(dataloader):
        ego_frame, exo_frame, ego_mask, exo_mask, ego_class, exo_class,\
              region_ego, region_exo,ego_txt_feat,exo_txt_feat\
            =batch
        ego_frame, exo_frame, ego_mask, exo_mask,region_ego,region_exo,\
            ego_txt_feat, exo_txt_feat = \
            ego_frame.cuda(), exo_frame.cuda(), ego_mask.cuda(), exo_mask.cuda(),\
            region_ego.cuda(),region_exo.cuda(), ego_txt_feat.cuda(), exo_txt_feat.cuda()
        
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
        exo_pred_mask=exo_logit_masks.argmax(dim=1)
        # compute loss
        exo_mask_loss, exo_region_loss, exo_size_obj_loss, exo_loc_obj_loss = \
            model.module.compute_objective_with_region_and_object_loss(exo_logit_masks, exo_mask, region=torch.ones_like(exo_mask,device=exo_mask.device))

        # size
        exo_pred_size=exo_pred_size+exo_pred_mask.sum().item()
        exo_size=exo_size+exo_mask.sum().item()
        # new measure
        exo_pred_mask=exo_pred_mask.detach().cpu().long().numpy()
        exo_mask_copy=exo_mask.squeeze(dim=1).detach().cpu().long().numpy()
        exo_evals=db_eval(exo_mask_copy, exo_pred_mask)
        new_exo_iou=new_exo_iou+np.mean(exo_evals['J'])
        new_exo_f=new_exo_f+np.mean(exo_evals['F'])

        # exo-> ego
        exo_support_masks=F.interpolate(exo_mask, (384,384), mode='nearest')
        exo_support_masks=torch.squeeze(exo_support_masks,dim=1)
        ego_logit_masks = model.module.my_predict_mask_nshot(query_feats=ego_frame_feats, 
                                support_feats=exo_frame_feats,
                                support_mask=exo_support_masks)
        ego_pred_mask=ego_logit_masks.argmax(dim=1)
        # compute loss

        ego_mask_loss, ego_region_loss, ego_size_obj_loss, ego_loc_obj_loss = \
            model.module.compute_objective_with_region_and_object_loss(ego_logit_masks, ego_mask, region=torch.ones_like(ego_mask,device=ego_mask.device))

        # if exo_logit_masks.size()[0]>1:
        #     ccc_loss=model.module.cycle_consistency_contrastive_loss_with_dice(ego_logit_masks, exo_logit_masks, ego_mask, exo_mask)
        #     loss=loss+ccc_loss
        #     avg_ccc_loss=avg_ccc_loss+ccc_loss.item()
        #     avg_ccc_batch_count=avg_ccc_batch_count+1
        
        # size
        ego_pred_size=ego_pred_size+ego_pred_mask.sum().item()
        ego_size=ego_size+ego_mask.sum().item()

        # new measure
        ego_pred_mask=ego_pred_mask.detach().cpu().squeeze(dim=1).long().numpy()
        ego_mask_copy=ego_mask.squeeze(dim=1).detach().cpu().long().numpy()
        ego_evals=db_eval(ego_mask_copy, ego_pred_mask)
        new_ego_iou=new_ego_iou+np.mean(ego_evals['J'])
        new_ego_f=new_ego_f+np.mean(ego_evals['F'])


        avg_mask_loss=avg_mask_loss+exo_mask_loss.item()+ego_mask_loss.item()
        avg_size_loss=avg_size_loss+exo_size_obj_loss.item()+ego_size_obj_loss.item()
        avg_loc_loss=avg_loc_loss+exo_loc_obj_loss.item()+ego_loc_obj_loss.item()


    exo_iou= round(exo_iou/(idx+1),4)
    ego_iou= round(ego_iou/(idx+1),4)
    exo_f= round(exo_f/(idx+1),4)
    ego_f= round(ego_f/(idx+1),4)

    new_exo_iou= round(new_exo_iou/(idx+1),4)
    new_ego_iou= round(new_ego_iou/(idx+1),4)
    new_exo_f= round(new_exo_f/(idx+1),4)
    new_ego_f= round(new_ego_f/(idx+1),4)

    avg_mask_loss=round(avg_mask_loss/(idx+1),4)
    avg_size_loss=round(avg_size_loss/(idx+1),4)
    avg_loc_loss=round(avg_loc_loss/(idx+1),4)
    avg_ccc_loss=round(avg_ccc_loss/(avg_ccc_batch_count+1),4)


    ego_pred_size=ego_pred_size/args.bsz/(480*480)*100
    ego_size=ego_size/args.bsz/(480*480)*100
    exo_pred_size=exo_pred_size/args.bsz/(480*480)*100
    exo_size=exo_size/args.bsz/(480*480)*100
    ego_pred_size= round(ego_pred_size/(idx+1),4)
    ego_size= round(ego_size/(idx+1),4)
    exo_pred_size= round(exo_pred_size/(idx+1),4)
    exo_size= round(exo_size/(idx+1),4)

    # print("[exo_iou, exo_f, ego_iou, ego_f]", [exo_iou, exo_f, ego_iou, ego_f])
    print("new [exo_iou, exo_f, ego_iou, ego_f]", [new_exo_iou, new_exo_f, new_ego_iou, new_ego_f])
    print("[exo size, exo pred size, ego size, ego pred size] ", [exo_size, exo_pred_size, ego_size, ego_pred_size])
    print("[mask loss, size loss, loc loss, ccc_loss] ", [avg_mask_loss, avg_size_loss, avg_loc_loss, avg_ccc_loss])

    return None




if __name__ == '__main__':
    def count_parameters(model):
        return sum(p.numel() for p in model.parameters())

    # Arguments parsing
    args = parse_opts()

    # ddp backend initialization
    torch.distributed.init_process_group(backend='nccl')
    torch.cuda.set_device(args.local_rank)

    # Model initialization
    model = DCAMA_noback(args.backbone, args.feature_extractor_path, True)
    device = torch.device("cuda", args.local_rank)
    model.to(device)

    params = model.state_dict()

    map_location = {'cuda:%d' % 0: 'cuda:%d' % args.local_rank}

    state_dict = torch.load(args.load, map_location=map_location)
    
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
        text_fuser_state_dict = torch.load(args.text_fuser_path, map_location=map_location)
        text_fuser_state_dict = {k.replace("module.", ""): v for k, v in text_fuser_state_dict.items()}
        text_fuser.load_state_dict(text_fuser_state_dict, strict=True)

    model = nn.parallel.DistributedDataParallel(model, device_ids=[args.local_rank], output_device=args.local_rank,
                                                find_unused_parameters=False)

    text_fuser = nn.parallel.DistributedDataParallel(text_fuser, device_ids=[args.local_rank], output_device=args.local_rank,
                                                find_unused_parameters=False)
    # load backbone
    feature_extractor = SwinTransformer(img_size=384, patch_size=4, window_size=12, embed_dim=128,
                                            depths=[2, 2, 18, 2], num_heads=[4, 8, 16, 32]).to(device)
    feature_extractor.load_state_dict(torch.load(args.feature_extractor_path, map_location=map_location)['model'])
    feature_extractor.eval()



    print(f"Total parameters in text_fuser: {count_parameters(text_fuser)}")
    print(f"Total parameters in feature_extractor: {count_parameters(feature_extractor)}")
    print(f"Total parameters in model: {count_parameters(model)}")

    # Helper classes (for training) initialization
    optimizer = optim.SGD([
        {"params": model.module.parameters(), "lr": args.lr, "momentum": 0.9, "weight_decay": 0.0005, "nesterov": True},
        {"params": text_fuser.module.parameters(), "lr": args.lr, "momentum": 0.9, "weight_decay": 0.0005, "nesterov": True}
    ])

    os.makedirs(args.save_dir, exist_ok=True)

    # Train. `--train_step 1` uses the full training set; the paper's ablations
    # use `--train_step 10` (a randomly sampled 10% subset).
    trn_dataset=ImageEgoExo4DRelationMaskOnly('all',mode='train',step=args.train_step,max_num_objects=args.max_num_objects)
    train_sampler = DistributedSampler(trn_dataset)
    dataloader_trn = DataLoader(trn_dataset, batch_size=1, sampler=train_sampler,num_workers=1,pin_memory=True)

    tst_dataset=ImageEgoExo4DRelationMaskOnly('all',mode='train',step=args.val_step,max_num_objects=args.max_num_objects)
    tst_sampler = DistributedSampler(tst_dataset)
    dataloader_tst = DataLoader(tst_dataset, batch_size=1, sampler=tst_sampler,num_workers=args.nworker,pin_memory=True)

    tst_testing_dataset=EgoExo4DRelationMaskOnly('all',mode='test',step=args.test_step)
    dataloader_tst_testing = DataLoader(tst_testing_dataset, batch_size=args.bsz,num_workers=args.nworker,pin_memory=True)

    if args.local_rank == 0:
        print("total training sample:", trn_dataset.__len__(), 'training batches per GPU', len(dataloader_trn))
        print("total testing sample on training:", tst_dataset.__len__())
        print("total testing sample on testing:", tst_testing_dataset.__len__())
        print("first 15 epochs, region and ccc loss only")

    for epoch in range(args.nepoch):
        if args.local_rank == 0:
            print('rank', args.local_rank,'epoch:', epoch+1)

        adjust_learning_rate(optimizer, epoch, base_lr=args.lr, decay_factor=0.2, decay_epochs=[10, 20,])
        dataloader_trn.sampler.set_epoch(epoch)
        time_epoch_s=time.time()
        trn_loss = train(epoch, model, dataloader_trn, optimizer, feature_extractor, text_fuser, training=True)
        time_epoch_e=time.time()

        # evaluation
        if args.local_rank == 0:
            print((epoch+1),"th epoch training finished, time=",format(time_epoch_e - time_epoch_s, '.4f'))
            cur_model_path=os.path.join(args.save_dir, args.exp_name+"_visual_"+str(epoch+1)+".pt")
            torch.save(model.state_dict(),cur_model_path)
            cur_txt_fuser_path=os.path.join(args.save_dir, args.exp_name+"_fuser_"+str(epoch+1)+".pt")
            torch.save(text_fuser.state_dict(),cur_txt_fuser_path)
            with torch.no_grad():
                print('evaluating on training...')
                val_loss = train(epoch, model, dataloader_tst, optimizer, feature_extractor, text_fuser, training=False)
                print('evaluating on testing...')
                my_eval(model, dataloader_tst_testing, feature_extractor, text_fuser, training=False)

            