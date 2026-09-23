import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, utils
import torch.nn.functional as F
from typing import Any, Dict
from PIL import Image
import random
import warnings
import json
import copy
import time
import pickle
import re

# All dataset / cache locations live in configs/paths.py. Edit that file (or set
# the matching environment variables) before running anything in this repo.
from configs.paths import (
    EGOEXO_RELEASE_ROOT, PROCESSED_ROOT, FRAME_PATH, LABEL_PATH,
    TEXT_FEAT_PATH, VL14_TEXT_FEAT_PATH, NAME_MAP_PATH, VL14_NAME_MAP_PATH,
    DATA_INFO_ROOT, LLAVA_TEXT_TRAIN, LLAVA_TEXT_TEST,
    MAX_REGION_PATH, NMS_BOXES_PATH, VIS_OUT_DIR, LEGACY_PATH_PREFIX,
)

# 868724 ego-exo pairs at object level
# 411110 ego-exo image pairs
# 287454 ego frames

PATH_PREFIX=DATA_INFO_ROOT
llava2_processed_text=torch.load(LLAVA_TEXT_TRAIN)
llava2_processed_text_test=torch.load(LLAVA_TEXT_TEST)

# need to double check paths for testing and training
# name_map=torch.load(NAME_MAP_PATH)
name_map=torch.load(VL14_NAME_MAP_PATH)

total_objs=list(name_map.keys())
# remove certain words
remove_labels=['person', 'wall', 'floor', 'camera', 'background', 'door', 'other item']
# print("total objects", len(total_objs))
obj_to_rmv=[]
for key in total_objs:
    if any([remove_word in key for remove_word in remove_labels] ) or key == 'it':
        obj_to_rmv.append(key)
        del name_map[key]
# print("removed objects", len(obj_to_rmv))
# print("total objects after removal", len(list(name_map.keys())))

warnings.filterwarnings("ignore")

new_max_region=torch.load(MAX_REGION_PATH)

def remove_consecutive_duplicates(text):
    return re.sub(r'\b(\w+)(?:\s+\1)+\b', r'\1', text)

def LoadImg(path) :
    return Image.open(path).convert('RGB')

class EgoExo4DRelationMaskOnly(Dataset):

    def __init__(self, task, mode, split_ratio=None,step=1):
        # if_task: split task, train model individually for each task
        # mother path
        self.step=step
        self.release_path=EGOEXO_RELEASE_ROOT
        self.frame_path=FRAME_PATH
        self.label_path=LABEL_PATH
        self.text_path=TEXT_FEAT_PATH
        # self.text_path=VL14_TEXT_FEAT_PATH

        self.nms_boxes_path=NMS_BOXES_PATH

        self.task_list=["cooking", "health", "music", "basketball", "bike", 'soccer', 'all']
        self.task=task
        self.mode=mode
        # self.split_ratio=split_ratio
        # self.max_region=torch.load(MAX_REGION_PATH)
        # if exist
        data_info_path=PATH_PREFIX+"/total_info.pt"
        mask_only_info_path=PATH_PREFIX+"/mask_only_info.pt"
        # sub_mask_only_info_path=PATH_PREFIX+"/"+str(self.split_ratio)+"_mask_only_info.pt"

        if os.path.isfile(data_info_path):
            # print('found existing dataset info for',task, mode)
            total_info = torch.load(data_info_path)
            self.train_relation_takes=total_info['train_relation_takes']
            self.test_relation_takes=total_info['test_relation_takes']
            self.train_take_per_task=total_info['train_take_per_task']
            self.val_take_per_task=total_info['val_take_per_task']        
            self.test_take_per_task=total_info['test_take_per_task']

            # print("train", len(self.train_relation_takes))
            # print("test", len(self.test_relation_takes))

        else:
            # make dataset
            total_info = {}
            self.train_relation_takes, self.test_relation_takes, \
                self.train_take_per_task, self.test_take_per_task=\
                self.__scan__()
            total_info['train_relation_takes']=self.train_relation_takes
            total_info['test_relation_takes']=self.test_relation_takes
            total_info['train_take_per_task']=self.train_take_per_task
            total_info['test_take_per_task']=self.test_take_per_task
            # save paths
            torch.save(total_info, data_info_path)
        if os.path.isfile(mask_only_info_path):
            # print("found existing mask only info")
            mask_only_info = torch.load(mask_only_info_path)
            self.ego_frame_dict=mask_only_info['ego_frame_dict']
            self.exo_frame_dict=mask_only_info['exo_frame_dict']
            self.ego_label_dict=mask_only_info['ego_label_dict']
            self.exo_label_dict=mask_only_info['exo_label_dict']
        else:
            print("did not find mask only info, exit")
            exit()
        self.task_path_dict=self.__splits__()
        # merge val into train if use earlier version
        for task in self.task_list:
            if 'val_ego_frame' in self.task_path_dict[task].keys():
                self.task_path_dict[task]['train_ego_frame']=\
                    self.task_path_dict[task]['train_ego_frame']+\
                        self.task_path_dict[task]['val_ego_frame']
                
                self.task_path_dict[task]['train_exo_frame']=\
                    self.task_path_dict[task]['train_exo_frame']+\
                        self.task_path_dict[task]['val_exo_frame']
                
                self.task_path_dict[task]['train_ego_label']=\
                    self.task_path_dict[task]['train_ego_label']+\
                        self.task_path_dict[task]['val_ego_label']

                self.task_path_dict[task]['train_exo_label']=\
                    self.task_path_dict[task]['train_exo_label']+\
                        self.task_path_dict[task]['val_exo_label']
                
        # apply step
        self.task_path_dict['all']['train_ego_frame']=self.task_path_dict['all']['train_ego_frame'][::self.step] 
        self.task_path_dict['all']['train_exo_frame']=self.task_path_dict['all']['train_exo_frame'][::self.step] 
        self.task_path_dict['all']['train_ego_label']=self.task_path_dict['all']['train_ego_label'][::self.step] 
        self.task_path_dict['all']['train_exo_label']=self.task_path_dict['all']['train_exo_label'][::self.step] 
        self.task_path_dict['all']['test_ego_frame']=self.task_path_dict['all']['test_ego_frame'][::self.step] 
        self.task_path_dict['all']['test_exo_frame']=self.task_path_dict['all']['test_exo_frame'][::self.step] 
        self.task_path_dict['all']['test_ego_label']=self.task_path_dict['all']['test_ego_label'][::self.step] 
        self.task_path_dict['all']['test_exo_label']=self.task_path_dict['all']['test_exo_label'][::self.step] 



        if self.mode == "train":
            self.ego_frame_list=self.task_path_dict[self.task]['train_ego_frame']
            self.exo_frame_list=self.task_path_dict[self.task]['train_exo_frame']
            self.ego_label_list=self.task_path_dict[self.task]['train_ego_label']
            self.exo_label_list=self.task_path_dict[self.task]['train_exo_label']

        elif self.mode == "test":
            self.ego_frame_list=self.task_path_dict[self.task]['test_ego_frame']
            self.exo_frame_list=self.task_path_dict[self.task]['test_exo_frame']
            self.ego_label_list=self.task_path_dict[self.task]['test_ego_label']
            self.exo_label_list=self.task_path_dict[self.task]['test_exo_label']

        # # 25%, replace original
        # if os.path.isfile(sub_mask_only_info_path):

        #     # print("found existing "+str(self.split_ratio)+" percent subset mask only info")
        #     sub_mask_only_info = torch.load(sub_mask_only_info_path)
        #     self.task_path_dict=sub_mask_only_info
        #     # use additional 1/3
        #     self.task_path_dict['all']['train_ego_frame']=self.task_path_dict['all']['train_ego_frame'][::self.step] 
        #     self.task_path_dict['all']['train_exo_frame']=self.task_path_dict['all']['train_exo_frame'][::self.step] 
        #     self.task_path_dict['all']['train_ego_label']=self.task_path_dict['all']['train_ego_label'][::self.step] 
        #     self.task_path_dict['all']['train_exo_label']=self.task_path_dict['all']['train_exo_label'][::self.step] 
        #     self.task_path_dict['all']['test_ego_frame']=self.task_path_dict['all']['test_ego_frame'][::self.step] 
        #     self.task_path_dict['all']['test_exo_frame']=self.task_path_dict['all']['test_exo_frame'][::self.step] 
        #     self.task_path_dict['all']['test_ego_label']=self.task_path_dict['all']['test_ego_label'][::self.step] 
        #     self.task_path_dict['all']['test_exo_label']=self.task_path_dict['all']['test_exo_label'][::self.step] 

        #     # print("test", len(self.task_path_dict['all']['test_ego_frame']))

        # else:
        #     print("sub sampling "+str(self.split_ratio)+" percent mask only info")
        #     self.task_path_dict=self.__subset_splits__(ratio=self.split_ratio)
        #     torch.save(self.task_path_dict, sub_mask_only_info_path)
        #     # print(len(self.task_path_dict['all']['train_ego_frame']))

        return None
    
    def __len__(self):
        if self.mode=='train':
            key='train_ego_frame'
        elif self.mode=='test':
            key='test_ego_frame'

        return len(self.task_path_dict[self.task][key])
    

    
    def __rle_to_mask__(self, rle: Dict[str, Any]) -> np.ndarray:
        """Compute a binary mask from an uncompressed RLE."""
        h, w = rle["size"]
        mask = np.empty(h * w, dtype=bool)
        idx = 0
        parity = False
        for count in rle["counts"]:
            mask[idx : idx + count] = parity
            idx += count
            parity ^= True
        mask = mask.reshape(w, h)
        return mask.transpose() 



    def __getitem__(self, idx):
        time_s=time.time()

        ego_frame_path=self.ego_frame_list[idx]
        exo_frame_path=self.exo_frame_list[idx]
        ego_label_path=self.ego_label_list[idx]
        exo_label_path=self.exo_label_list[idx]
        # replace keyword for changed path
        if LEGACY_PATH_PREFIX in ego_frame_path:
            ego_frame_path=ego_frame_path.replace(LEGACY_PATH_PREFIX,PROCESSED_ROOT)
            exo_frame_path=exo_frame_path.replace(LEGACY_PATH_PREFIX,PROCESSED_ROOT)
            ego_label_path=ego_label_path.replace(LEGACY_PATH_PREFIX,PROCESSED_ROOT)
            exo_label_path=exo_label_path.replace(LEGACY_PATH_PREFIX,PROCESSED_ROOT)

        # load image
        ego_img=LoadImg(ego_frame_path)
        exo_img=LoadImg(exo_frame_path)
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        ego_frame=transform(ego_img)
        exo_frame=transform(exo_img)


        # print(img.size())

        # ego_frame=torch.from_numpy(np.asarray(LoadImg(ego_frame_path))).permute(2, 0, 1).to(torch.float) # c, h, w
        # exo_frame=torch.from_numpy(np.asarray(LoadImg(exo_frame_path))).permute(2, 0, 1).to(torch.float)
        # ego_frame=ego_frame_path
        # exo_frame=exo_frame_path

        # load label 
        ego_label=torch.load(ego_label_path)
        exo_label=torch.load(exo_label_path)

        # mask
        # ego_mask=torch.zeros_like(ego_frame)[0,:,:].to(torch.float)
        # exo_mask=torch.zeros_like(exo_frame)[0,:,:].to(torch.float)


        ego_mask_gnd=ego_label['mask']
        if ego_mask_gnd is not None:
            ego_mask= torch.from_numpy(self.__rle_to_mask__(ego_mask_gnd[0])).to(torch.float) # h, w
        else:
            ego_mask=torch.zeros_like(ego_frame)[0,:,:].to(torch.float)
            # print("zero ego_mask", ego_mask.size())
        exo_mask_gnd=exo_label['mask']
        if exo_mask_gnd is not None:
            exo_mask= torch.from_numpy(self.__rle_to_mask__(exo_mask_gnd[0])).to(torch.float) #  h, w
        else:
            exo_mask=torch.zeros_like(exo_frame)[0,:,:].to(torch.float)
        ego_mask=torch.unsqueeze(ego_mask,dim=0)
        exo_mask=torch.unsqueeze(exo_mask,dim=0)
        
        # class
        ego_class=ego_label['class'].to(torch.float)
        exo_class=exo_label['class'].to(torch.float)

        # # name
        ego_mask_name=copy.copy(ego_label_path)
        ego_mask_name=ego_mask_name.replace(self.label_path,'')
        ego_mask_name=ego_mask_name.replace('_gnd.pt','')
        ego_mask_name=ego_mask_name.replace('/','&')

        exo_mask_name=copy.copy(exo_label_path)
        exo_mask_name=exo_mask_name.replace(self.label_path,'')
        exo_mask_name=exo_mask_name.replace('_gnd.pt','')
        exo_mask_name=exo_mask_name.replace('/','&')



        # new region mask, entire
        region_exo=torch.ones(1,480,480)
        region_ego=torch.ones(1,480,480)
        exo_frame_name=exo_frame_path.replace(PROCESSED_ROOT,LEGACY_PATH_PREFIX)
        # exo_frame_name=exo_frame_name.replace(".jpg","")
        ego_frame_name=ego_frame_path.replace(PROCESSED_ROOT,LEGACY_PATH_PREFIX)
        # ego_frame_name=ego_frame_name.replace(".jpg","")

        
        if exo_frame_name in new_max_region.keys():
            
            # print('just to check, found region!')
            # check if region covers gnd
            [x1_min,y1_min,x2_max,y2_max]=new_max_region[exo_frame_name][0].long()
            temp_exo_box=torch.zeros(480,480)
            temp_exo_box[y1_min:y2_max,x1_min:x2_max]=1.
            exo_mask_box_and=torch.bitwise_and(exo_mask.view(480,480).long(),temp_exo_box.long())
            # if completely covered
            if torch.sum(exo_mask_box_and) == torch.sum(exo_mask):
                region_exo[:,:y1_min,:]=0.
                region_exo[:,y2_max:,:]=0.
                region_exo[:,:,:x1_min]=0.
                region_exo[:,:,x2_max:]=0.
    

        if ego_frame_name in new_max_region.keys():
            # print('just to check, found region!')
            # check if region covers gnd
            [x1_min,y1_min,x2_max,y2_max]=new_max_region[ego_frame_name][0].long()
            temp_ego_box=torch.zeros(480,480)
            temp_ego_box[y1_min:y2_max,x1_min:x2_max]=1.
            ego_mask_box_and=torch.bitwise_and(ego_mask.view(480,480).long(),temp_ego_box.long())
            # if completely covered
            if torch.sum(ego_mask_box_and) == torch.sum(ego_mask):
                region_ego[:,:y1_min,:]=0.
                region_ego[:,y2_max:,:]=0.
                region_ego[:,:,:x1_min]=0.
                region_ego[:,:,x2_max:]=0.
       
        # avg text feature
        # need to check if exist
        ego_txt_feat=[]
        exo_txt_feat=[]

        ego_text=[]
        exo_text=[]
        if self.mode=='train':
            if ego_frame_name in llava2_processed_text.keys() and exo_frame_name in llava2_processed_text.keys():
                ego_text=list(set(llava2_processed_text[ego_frame_name].split('.')))
                exo_text=list(set(llava2_processed_text[exo_frame_name].split('.')))
        elif self.mode=='test':
            # map the cached frame name back to the current data root
            exo_frame_name=exo_frame_path.replace(LEGACY_PATH_PREFIX,PROCESSED_ROOT)
            ego_frame_name=ego_frame_path.replace(LEGACY_PATH_PREFIX,PROCESSED_ROOT)
            if ego_frame_name in llava2_processed_text_test.keys() and exo_frame_name in llava2_processed_text_test.keys():
                ego_text=list(set(llava2_processed_text_test[ego_frame_name].split('.')))
                exo_text=list(set(llava2_processed_text_test[exo_frame_name].split('.')))
        
        if len(ego_text)>0:
            for ego_obj in ego_text:
                ego_obj=remove_consecutive_duplicates(ego_obj)
                if ego_obj in name_map.keys():
                    # print('obj found in map')
                    # load text npy feature
                    cur_text_path=self.text_path+str(name_map[ego_obj])+".npy"
                    ego_text_feature=torch.from_numpy(np.load(cur_text_path)).to(torch.float)
                    ego_txt_feat.append(ego_text_feature)
        if len(exo_text)>0:
            for exo_obj in exo_text:
                if exo_obj in name_map.keys():
                    exo_obj=remove_consecutive_duplicates(exo_obj)
                    # load text npy feature
                    cur_text_path=self.text_path+str(name_map[exo_obj])+".npy"
                    exo_text_feature=torch.from_numpy(np.load(cur_text_path)).to(torch.float)
                    exo_txt_feat.append(exo_text_feature)

        # avg
        if len(ego_txt_feat)>0:
            ego_txt_feat=torch.stack(ego_txt_feat)
            ego_txt_feat=torch.mean(ego_txt_feat,dim=0).view(1,-1)
        else:
            ego_txt_feat=torch.zeros(1,512) # or 512 if base

        if len(exo_txt_feat)>0:
            exo_txt_feat=torch.stack(exo_txt_feat)
            exo_txt_feat=torch.mean(exo_txt_feat,dim=0).view(1,-1)
        else:
            exo_txt_feat=torch.zeros(1,512)
       
                            
        return ego_frame, exo_frame, ego_mask, exo_mask, ego_class, exo_class, region_ego, region_exo,ego_txt_feat, exo_txt_feat #, ego_frame_path, exo_frame_path


    def __scan__(self):
        # takes
        annotation_dir = os.path.join(self.release_path, "annotations/")
        train_relation_ann = json.load(open(os.path.join(annotation_dir, "relations_train.json")))
        train_relation_objs = train_relation_ann["annotations"]
        train_relation_takes = list(train_relation_objs.keys())
        test_relation_ann = json.load(open(os.path.join(annotation_dir, "relations_val.json")))
        test_relation_objs = test_relation_ann["annotations"]
        test_relation_takes = list(test_relation_objs.keys())
        
        remove_non_exist=[]
        # remove non exist in train
        for uid in train_relation_takes:
            annotation = train_relation_ann["annotations"][uid]
            take_name = annotation['take_name']
            temp_path = os.path.join(self.frame_path, take_name)
            # if take_name=="upenn_0722_Violin_1_4":
            #     # 75f558ea-bd55-4882-9142-edbeab8d94bb
            #     print(uid)
        
            if os.path.exists(temp_path) is not True:
                remove_non_exist.append(uid)
        for uid in remove_non_exist:
            train_relation_takes.remove(uid)
        
        # per task
        train_take_per_task={}
        test_take_per_task={}
        for task in self.task_list:
            train_take_per_task[task]=[]
            test_take_per_task[task]=[]

        # train
        for count, take_uid in enumerate(train_relation_takes): 
            annotation = train_relation_objs[take_uid]
            item=annotation['take_name']
            if 'cooking' in item or 'omelet' in item or "salad" in item or "Cooking" in item or "sushi" in item:
                train_take_per_task['cooking'].append(take_uid)
            elif 'bike' in item:
                train_take_per_task['bike'].append(take_uid)
            elif 'basketball' in item:
                train_take_per_task['basketball'].append(take_uid)
            elif 'soccer' in item:
                train_take_per_task['soccer'].append(take_uid)
            elif 'Guitar' in item or 'Piano' in item or 'Violin' in item or 'music' in item:
                train_take_per_task['music'].append(take_uid)
            elif 'covid' in item or 'cpr' in item  or 'pcr' in item:
                train_take_per_task['health'].append(take_uid)
            elif 'bouldering' in item:
                pass
            else:
                print(item)
    

        
        # test
        for count, take_uid in enumerate(test_relation_takes): 
            annotation = test_relation_objs[take_uid]
            item=annotation['take_name']
            if 'cooking' in item or 'omelet' in item or "salad" in item or "Cooking" in item or "sushi" in item:
                test_take_per_task['cooking'].append(take_uid)
            elif 'bike' in item:
                test_take_per_task['bike'].append(take_uid)
            elif 'basketball' in item:
                test_take_per_task['basketball'].append(take_uid)
            elif 'soccer' in item:
                test_take_per_task['soccer'].append(take_uid)
            elif 'Guitar' in item or 'Piano' in item or 'Violin' in item or 'music' in item:
                test_take_per_task['music'].append(take_uid)
            elif 'covid' in item or 'cpr' in item  or 'pcr' in item:
                test_take_per_task['health'].append(take_uid)
            elif 'bouldering' in item:
                pass
            else:
                print(item)

        return train_relation_takes, test_relation_takes, train_take_per_task, test_take_per_task
        
    

    # def __train_val_split__(self):
    #     # split at take level from train, may need to do it before loading....
    #     # maybe we can build a .txt to load paths 
        
    #     val_take_per_task={}
    #     for task in self.task_list:
    #         val_take_per_task[task]=[]

    #     for task in self.task_list[:6]:
    #         indices=list(np.arange(len(self.train_take_per_task[task])))
    #         np.random.shuffle(indices)
    #         split = int(np.floor(0.2 * len(indices)))
    #         # move from train to val
            
    #         for i in range(split):
    #             take_uid=self.train_take_per_task[task][indices[i]]
    #             val_take_per_task[task].append(take_uid)

    #         for take_uid in val_take_per_task[task]:
    #              self.train_take_per_task[task].remove(take_uid)
        
    #     # merge to all
    #     for task in self.task_list[:6]:
    #         self.train_take_per_task['all']=\
    #         self.train_take_per_task['all']+self.train_take_per_task[task]
    #         val_take_per_task['all']=\
    #         val_take_per_task['all']+val_take_per_task[task]

    #     return val_take_per_task
    
    def __make_pair_helper__(self, annotation):
        ego_frame_path=[]
        exo_frame_path=[]
        ego_label_path=[]
        exo_label_path=[]

        frame_take_dir_path=os.path.join(self.frame_path,annotation['take_name'])
        label_take_dir_path=os.path.join(self.label_path,annotation['take_name'])
        object_masks = annotation['object_masks']
        cur_obj_list= list(object_masks.keys())
        obj_remove_list=[]
        # print(annotation['take_name'])
        # print("cur_obj_list before remove", cur_obj_list)
        obj_cam_dict={}
        for obj in cur_obj_list:
            obj_cam_dict[obj]=list(object_masks[obj].keys())
            cam_remove_list=[]
            # check ligit cams
            for cam in  obj_cam_dict[obj]:
                if len(object_masks[obj][cam]['annotated_frames'])==0:
                    cam_remove_list.append(cam)
            for cam in cam_remove_list:
                obj_cam_dict[obj].remove(cam)
            # check ligit obj
            if len(obj_cam_dict[obj]) >=2 and any(cam.startswith('aria') for cam in obj_cam_dict[obj]):
                pass
            else:
                obj_remove_list.append(obj)
        for obj in obj_remove_list:
            cur_obj_list.remove(obj)
        # print("obj_cam_dict", obj_cam_dict)
        # print("cur_obj_list after remove", cur_obj_list)
        # print()

        for obj in cur_obj_list:
            # print(obj)
            # obj name
            new_obj=copy.copy(obj)
            new_obj=new_obj.replace('/', '_')
            new_obj=new_obj.replace(' ', '_')
            new_obj=new_obj.replace('__', '_')
            new_obj=new_obj.replace('.', '')
            label_obj_dir_path=os.path.join(label_take_dir_path, new_obj)
            # lookup ego cam
            for cam in obj_cam_dict[obj]:
                if cam.startswith('aria'):
                    ego_cam=cam
                    obj_cam_dict[obj].remove(cam)
            ego_cam_frame_path=os.path.join(frame_take_dir_path, ego_cam)
            ego_label_frame_path=os.path.join(label_obj_dir_path, ego_cam)
            # partition exo cams
            # obj_cam_dict[obj] = obj_cam_dict[obj].remove(ego_cam)
            # print(obj_cam_dict[obj])
            exo_cams=obj_cam_dict[obj]
            for exo_cam in exo_cams:
                # path
                exo_cam_frame_path=os.path.join(frame_take_dir_path, exo_cam)
                exo_label_frame_path=os.path.join(label_obj_dir_path, exo_cam)
                # frames
                ego_annotated_frames=object_masks[obj][ego_cam]['annotated_frames']
                exo_annotated_frames=object_masks[obj][exo_cam]['annotated_frames']
                mutual_frames=list(set(ego_annotated_frames).intersection(set(exo_annotated_frames)))

                for frame in mutual_frames:
                    ego_frame_p=os.path.join(ego_cam_frame_path, 'frame_{:d}.jpg'.format(frame))
                    exo_frame_p=os.path.join(exo_cam_frame_path, 'frame_{:d}.jpg'.format(frame))
                    ego_frame_path.append(ego_frame_p)
                    exo_frame_path.append(exo_frame_p)
                    ego_label_p=os.path.join(ego_label_frame_path, 'frame_{:d}_gnd.pt'.format(frame))
                    exo_label_p=os.path.join(exo_label_frame_path, 'frame_{:d}_gnd.pt'.format(frame))
                    ego_label_path.append(ego_label_p)
                    exo_label_path.append(exo_label_p)



        return ego_frame_path, exo_frame_path, ego_label_path, exo_label_path
    
    def __make_pair_path__(self):
        # takes from gnd
        annotation_dir = os.path.join(self.release_path, "annotations/")
        train_relation_ann = json.load(open(os.path.join(annotation_dir, "relations_train.json")))
        train_relation_objs = train_relation_ann["annotations"]
        test_relation_ann = json.load(open(os.path.join(annotation_dir, "relations_val.json")))
        test_relation_objs = test_relation_ann["annotations"]

        ego_frame_dict={}
        exo_frame_dict={}
        ego_label_dict={}
        exo_label_dict={}

        total=0
        for take_uid in self.train_relation_takes:
            annotation = train_relation_objs[take_uid]
            ego_frame_path, exo_frame_path, ego_label_path, exo_label_path = self.__make_pair_helper__(annotation)
            if len(ego_frame_path)!=len(exo_frame_path) or \
              len(ego_frame_path) != len(ego_label_path) or \
              len(ego_frame_path) != len(exo_label_path) or \
              len(exo_frame_path) != len(ego_label_path) or \
              len(ego_label_path) != len(exo_label_path):
                print(annotation['take_name'], 'not equal! ')
            total=total+len(ego_frame_path)
            ego_frame_dict[take_uid]=ego_frame_path
            exo_frame_dict[take_uid]=exo_frame_path
            ego_label_dict[take_uid]=ego_label_path
            exo_label_dict[take_uid]=exo_label_path
        # print('total frame pair', total)
        
        for take_uid in self.test_relation_takes:
            annotation = test_relation_objs[take_uid]
            ego_frame_path, exo_frame_path, ego_label_path, exo_label_path = self.__make_pair_helper__(annotation)
            if len(ego_frame_path)!=len(exo_frame_path) or \
              len(ego_frame_path) != len(ego_label_path) or \
              len(ego_frame_path) != len(exo_label_path) or \
              len(exo_frame_path) != len(ego_label_path) or \
              len(ego_label_path) != len(exo_label_path):
                print(annotation['take_name'], 'not equal! ')
 
            ego_frame_dict[take_uid]=ego_frame_path
            exo_frame_dict[take_uid]=exo_frame_path
            ego_label_dict[take_uid]=ego_label_path
            exo_label_dict[take_uid]=exo_label_path

        return ego_frame_dict, exo_frame_dict, ego_label_dict, exo_label_dict

 
    def __helper_blend_mask__(self, exo_img, exo_mask, ego_img, ego_mask, batch, task):
        alpha=0.5

        input_img = exo_img.permute(1, 2, 0).numpy().astype(np.uint8) # h,w,c
        # im2 = Image.fromarray(input_img)
        # im2.save(VIS_OUT_DIR+str(batch)+"_exo_input.jpeg")
        binary_mask = torch.squeeze(exo_mask,dim=0).numpy().astype(np.uint8) # h,w

        mask_image = np.zeros(input_img.shape, np.uint8) # h,w,c
        mask_image[:, :, 1] = 255 # not sure why 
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
        os.makedirs(VIS_OUT_DIR, exist_ok=True)
        im.save(VIS_OUT_DIR+task+"_"+str(batch)+"_exo_blend.jpeg")




        input_img = ego_img.permute(1, 2, 0).numpy().astype(np.uint8) # h,w,c
        # im4 = Image.fromarray(input_img)
        # im4.save(VIS_OUT_DIR+str(batch)+"_ego_input.jpeg")
        binary_mask = torch.squeeze(ego_mask,dim=0).numpy().astype(np.uint8) # h,w

        mask_image = np.zeros(input_img.shape, np.uint8) # h,w,c
        mask_image[:, :, 1] = 255 # not sure why 
        mask_image = mask_image * np.repeat(binary_mask[:, :, np.newaxis], 3, axis=2)

        blend_image = input_img[:, :, :]
        pos_idx = binary_mask > 0
        for ind in range(input_img.ndim):
            ch_img1 = input_img[:, :, ind]
            ch_img2 = mask_image[:, :, ind]
            ch_img3 = blend_image[:, :, ind]
            ch_img3[pos_idx] = alpha * ch_img1[pos_idx] + (1 - alpha) * ch_img2[pos_idx]
            blend_image[:, :, ind] = ch_img3
        
        
        im3 = Image.fromarray(blend_image)
        os.makedirs(VIS_OUT_DIR, exist_ok=True)
        im3.save(VIS_OUT_DIR+task+"_"+str(batch)+"_ego_blend.jpeg")

        return None
    



    def __splits__(self, seed=1):
        # train val test split
        task_path_dict={}

        for task in self.task_list[:6]:
            task_path_dict[task]={}
            # train
            task_path_dict[task]['train_ego_frame']=[]
            task_path_dict[task]['train_exo_frame']=[]
            task_path_dict[task]['train_ego_label']=[]
            task_path_dict[task]['train_exo_label']=[]
            self.train_take_per_task[task]=self.train_take_per_task[task]+self.val_take_per_task[task]
            for take_uid in self.train_take_per_task[task]:
                task_path_dict[task]['train_ego_frame']=\
                    task_path_dict[task]['train_ego_frame']+self.ego_frame_dict[take_uid]
                task_path_dict[task]['train_exo_frame']=\
                    task_path_dict[task]['train_exo_frame']+self.exo_frame_dict[take_uid]
                task_path_dict[task]['train_ego_label']=\
                    task_path_dict[task]['train_ego_label']+self.ego_label_dict[take_uid]
                task_path_dict[task]['train_exo_label']=\
                    task_path_dict[task]['train_exo_label']+self.exo_label_dict[take_uid]
            
            
            # test
            task_path_dict[task]['test_ego_frame']=[]
            task_path_dict[task]['test_exo_frame']=[]
            task_path_dict[task]['test_ego_label']=[]
            task_path_dict[task]['test_exo_label']=[]
            for take_uid in self.test_take_per_task[task]:
                task_path_dict[task]['test_ego_frame']=\
                    task_path_dict[task]['test_ego_frame']+self.ego_frame_dict[take_uid]
                task_path_dict[task]['test_exo_frame']=\
                    task_path_dict[task]['test_exo_frame']+self.exo_frame_dict[take_uid]
                task_path_dict[task]['test_ego_label']=\
                    task_path_dict[task]['test_ego_label']+self.ego_label_dict[take_uid]
                task_path_dict[task]['test_exo_label']=\
                    task_path_dict[task]['test_exo_label']+self.exo_label_dict[take_uid]
       
        # merge to all
        task_path_dict['all']={}
        task_path_dict['all']['train_ego_frame']=[]
        task_path_dict['all']['train_exo_frame']=[]
        task_path_dict['all']['train_ego_label']=[]
        task_path_dict['all']['train_exo_label']=[]
        task_path_dict['all']['test_ego_frame']=[]
        task_path_dict['all']['test_exo_frame']=[]
        task_path_dict['all']['test_ego_label']=[]
        task_path_dict['all']['test_exo_label']=[]

        for task in self.task_list[:6]:
            task_path_dict['all']['train_ego_frame']=\
        task_path_dict['all']['train_ego_frame']+task_path_dict[task]['train_ego_frame']
            task_path_dict['all']['train_exo_frame']=\
        task_path_dict['all']['train_exo_frame']+task_path_dict[task]['train_exo_frame']
            task_path_dict['all']['train_ego_label']=\
        task_path_dict['all']['train_ego_label']+task_path_dict[task]['train_ego_label']
            task_path_dict['all']['train_exo_label']=\
        task_path_dict['all']['train_exo_label']+task_path_dict[task]['train_exo_label']
            
            task_path_dict['all']['test_ego_frame']=\
        task_path_dict['all']['test_ego_frame']+task_path_dict[task]['test_ego_frame']
            task_path_dict['all']['test_exo_frame']=\
        task_path_dict['all']['test_exo_frame']+task_path_dict[task]['test_exo_frame']
            task_path_dict['all']['test_ego_label']=\
        task_path_dict['all']['test_ego_label']+task_path_dict[task]['test_ego_label']
            task_path_dict['all']['test_exo_label']=\
        task_path_dict['all']['test_exo_label']+task_path_dict[task]['test_exo_label']
        
        return  task_path_dict

    def __helper_statistics__(self):
        # check number of pairs of images
        # # from image folder
        # total_pairs=0
        # for take in os.listdir(self.frame_path):
        #     take_path=os.path.join(self.frame_path, take)
        #     for cam in os.listdir(take_path):
        #         if cam.startswith("aria"):
        #         #     pass
        #         # else:
        #             cam_path=os.path.join(take_path, cam)
        #             total_pairs=len(os.listdir(cam_path))+total_pairs
        # print("extracted ego frames", total_pairs)


        annotation_dir = os.path.join(self.release_path, "annotations/")
        train_relation_ann = json.load(open(os.path.join(annotation_dir, "relations_train.json")))
        train_relation_objs = train_relation_ann["annotations"]
        test_relation_ann = json.load(open(os.path.join(annotation_dir, "relations_val.json")))
        test_relation_objs = test_relation_ann["annotations"]
        for task in self.task_list[:6]:
            curent_train = self.train_take_per_task[task] + self.val_take_per_task[task]
            curent_test =  self.test_take_per_task[task] 
            current_task = curent_train+curent_test
            num_takes=len(current_task)
            num_objs=0
            num_ego_masks=0
            num_exo_masks=0

            takes_to_remove=0
            objs_to_remove=0
            
            for take_uid in current_task:
                if take_uid in train_relation_objs.keys():
                    annotation = train_relation_objs[take_uid]
                else:
                    annotation = test_relation_objs[take_uid]                
                object_masks = annotation['object_masks']
                num_objs = len(object_masks.keys())+num_objs
                obj_list = list(object_masks.keys()).copy()
                obj_to_remove=[]
                for obj in list(object_masks.keys()):
                    # cam
                    num_ego_cams=0
                    num_exo_cams=0
                    cam_to_remove=[]
                    # new_obj_cam_list=list(object_masks[obj].keys()).copy()
                    for cam in list(object_masks[obj].keys()):
                        if cam.startswith('aria'):
                            num_ego_cams=num_ego_cams+1
                            if len(object_masks[obj][cam]['annotated_frames'])==0:
                                cam_to_remove.append(cam)
                            else:
                                num_ego_masks=num_ego_masks+len(object_masks[obj][cam]['annotation'].keys())

                        else:
                            if len(object_masks[obj][cam]['annotated_frames'])==0:
                                cam_to_remove.append(cam)
                            else:
                                num_exo_masks=num_exo_masks+len(object_masks[obj][cam]['annotation'].keys())

                    original_cam_list = list(object_masks[obj].keys())
                    if len(cam_to_remove)>0:
                        for cam in cam_to_remove:
                            original_cam_list.remove(cam)
                    if len(original_cam_list) >=2 and any(cam.startswith('aria') for cam in original_cam_list):
                        pass
                    else:
                        obj_to_remove.append(obj)
                        # print("remove obj", new_obj_cam_list)
                if len(obj_to_remove)>0:
                    objs_to_remove=objs_to_remove+len(obj_to_remove)
                    for obj in obj_to_remove:
                        obj_list.remove(obj)
                

                if len(obj_list) == 0:
                    takes_to_remove=takes_to_remove+1
                    # print("remove takes", annotation['take_name'])
                    current_task.remove(take_uid)
            print(task)
            num_takes=num_takes-takes_to_remove
            num_objs=num_objs-objs_to_remove
            print("takes", num_takes,"obj",
                  num_objs, "ego_mask", num_ego_masks, 
                  "exo_mask",num_exo_masks,)
                #   "invalid objs",objs_to_remove , 
                #   "invalid take", takes_to_remove)


        


        

        # # per task
        # for task in self.task_list[:6]:
        #     current_task_train_uids=self.train_take_per_task[task]+self.val_take_per_task[task]
        #     current_task_train_uids=self.test_take_per_task[task]
        #     for take_uid in current_task_train_uids:
        #         annotation = train_relation_objs[take_uid]



        return None

if __name__ ==  "__main__":
    train_dataset=EgoExo4DRelationMaskOnly('all',mode='train',step=10)
    train_ego_frames=train_dataset.ego_frame_list
    train_exo_frames=train_dataset.exo_frame_list
    train_frames=list(set(train_ego_frames+train_exo_frames))
    print(len(train_frames))
    # check_saved=torch.load(<path to a cached frame-subset list>)
    # print(set(train_frames)==set(check_saved))
    # train_dataloader = DataLoader(train_dataset, batch_size=10)

    # print(len(train_dataloader))
    # ego_covered=0
    # exo_covered=0
    # for i, data in enumerate(train_dataloader, 0):
    #     ego_frame, exo_frame, ego_mask, exo_mask, ego_class, exo_class, region_ego, region_exo,ego_txt_feat,exo_txt_feat=data
    #     print(ego_class.size())
        # blur image
        # blur = transforms.GaussianBlur(kernel_size=(5, 7), sigma=(5, 7))
        # for idx in range(ego_frame.size()[0]):
        #     if exo_mask_name[idx] in exo_regions.keys():
        #         # check if region covers gnd
        #         [x1_min,y1_min,x2_max,y2_max]=exo_regions[exo_mask_name[idx]]
        #         temp_exo_box=torch.zeros(480,480)
        #         temp_exo_box[y1_min:y2_max,x1_min:x2_max]=1.
        #         exo_mask_box_and=torch.bitwise_and(exo_mask[idx].view(480,480).long(),temp_exo_box.long())
        #         # if completely covered

        #         if torch.sum(exo_mask_box_and) == torch.sum(exo_mask[idx]):
        #             exo_covered=exo_covered+1
        #         # else:
        #         #     print(torch.sum(exo_mask_box_and),torch.sum(exo_mask[idx]))
        #             # exo_frame_blur=blur(torch.clone(exo_frame[idx]))
        #             # exo_frame_blur[:,y1_min:y2_max,x1_min:x2_max]=exo_frame[:,y1_min:y2_max,x1_min:x2_max]
        #             # exo_frame=exo_frame_blur

        #     if ego_mask_name[idx] in ego_regions.keys():
        #         [x1_min,y1_min,x2_max,y2_max]=ego_regions[ego_mask_name[idx]]
        #         temp_ego_box=torch.zeros(480,480)
        #         temp_ego_box[y1_min:y2_max,x1_min:x2_max]=1.
        #         ego_mask_box_and=torch.bitwise_and(ego_mask[idx].view(480,480).long(),temp_ego_box.long())
        #         # if completely covered
        #         if torch.sum(ego_mask_box_and) == torch.sum(ego_mask[idx]):
        #             ego_covered=ego_covered+1
        #         # else:
        #         #     print(torch.sum(ego_mask_box_and),torch.sum(ego_mask[idx]))

        #             # ego_frame_blur=blur(torch.clone(ego_frame))
        #             # ego_frame_blur[:,y1_min:y2_max,x1_min:x2_max]=ego_frame[:,y1_min:y2_max,x1_min:x2_max]
        #             # ego_frame=ego_frame_blur
        # if (i+1)%25==0:
        #     print(i+1,'batches', 32*(i+1),'images')
        #     print('ego_covered',ego_covered)
        #     print('exo_covered',exo_covered)






        # def __subset_splits__(self,ratio=0.25):
        # step= int(1/ratio)
        # sub_task_path_dict={}

        # for task in self.task_list:
        #     sub_task_path_dict[task]={}
        #     sub_task_path_dict[task]['train_ego_frame']=[]
        #     sub_task_path_dict[task]['train_exo_frame']=[]
        #     sub_task_path_dict[task]['train_ego_label']=[]
        #     sub_task_path_dict[task]['train_exo_label']=[]

        #     sub_task_path_dict[task]['test_ego_frame']=[]
        #     sub_task_path_dict[task]['test_exo_frame']=[]
        #     sub_task_path_dict[task]['test_ego_label']=[]
        #     sub_task_path_dict[task]['test_exo_label']=[]

        # for task in self.task_list[:6]:
        #     # train
        #     sub_task_path_dict[task]['train_ego_frame']=self.task_path_dict[task]['train_ego_frame'][::step] 
        #     sub_task_path_dict[task]['train_exo_frame']=self.task_path_dict[task]['train_exo_frame'][::step]
        #     sub_task_path_dict[task]['train_ego_label']=self.task_path_dict[task]['train_ego_label'][::step]
        #     sub_task_path_dict[task]['train_exo_label']=self.task_path_dict[task]['train_exo_label'][::step]
        #     # test
        #     sub_task_path_dict[task]['test_ego_frame']=self.task_path_dict[task]['test_ego_frame'][::step] 
        #     sub_task_path_dict[task]['test_exo_frame']=self.task_path_dict[task]['test_exo_frame'][::step]
        #     sub_task_path_dict[task]['test_ego_label']=self.task_path_dict[task]['test_ego_label'][::step]
        #     sub_task_path_dict[task]['test_exo_label']=self.task_path_dict[task]['test_exo_label'][::step]

        # # all
        # for task in self.task_list[:6]:
        #     sub_task_path_dict['all']['train_ego_frame']=\
        # sub_task_path_dict['all']['train_ego_frame']+sub_task_path_dict[task]['train_ego_frame']
        #     sub_task_path_dict['all']['train_exo_frame']=\
        # sub_task_path_dict['all']['train_exo_frame']+sub_task_path_dict[task]['train_exo_frame']
        #     sub_task_path_dict['all']['train_ego_label']=\
        # sub_task_path_dict['all']['train_ego_label']+sub_task_path_dict[task]['train_ego_label']
        #     sub_task_path_dict['all']['train_exo_label']=\
        # sub_task_path_dict['all']['train_exo_label']+sub_task_path_dict[task]['train_exo_label']
            
        #     sub_task_path_dict['all']['test_ego_frame']=\
        # sub_task_path_dict['all']['test_ego_frame']+sub_task_path_dict[task]['test_ego_frame']
        #     sub_task_path_dict['all']['test_exo_frame']=\
        # sub_task_path_dict['all']['test_exo_frame']+sub_task_path_dict[task]['test_exo_frame']
        #     sub_task_path_dict['all']['test_ego_label']=\
        # sub_task_path_dict['all']['test_ego_label']+sub_task_path_dict[task]['test_ego_label']
        #     sub_task_path_dict['all']['test_exo_label']=\
        # sub_task_path_dict['all']['test_exo_label']+sub_task_path_dict[task]['test_exo_label']
        
          
        # return sub_task_path_dict