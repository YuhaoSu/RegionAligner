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
import os
from collections import defaultdict
import re

# All dataset / cache locations live in configs/paths.py. Edit that file (or set
# the matching environment variables) before running anything in this repo.
from configs.paths import (
    EGOEXO_RELEASE_ROOT, PROCESSED_ROOT, FRAME_PATH, LABEL_PATH,
    TEXT_FEAT_PATH, VL14_TEXT_FEAT_PATH, NAME_MAP_PATH, VL14_NAME_MAP_PATH,
    DATA_INFO_ROOT, LLAVA_TEXT_TRAIN, LLAVA_TEXT_TEST, LLAVA_TEXT_FULL,
    GPT_TEXT, MAX_REGION_PATH, NMS_BOXES_PATH, VIS_OUT_DIR, LEGACY_PATH_PREFIX,
)

# update path
def to_dataset_path(path):
    return path.replace(LEGACY_PATH_PREFIX, PROCESSED_ROOT) if LEGACY_PATH_PREFIX in path else path

def remove_consecutive_duplicates(text):
    return re.sub(r'\b(\w+)(?:\s+\1)+\b', r'\1', text)

def group_by_image_level(ego_frame_paths, exo_frame_paths, ego_label_paths, exo_label_paths,max_num_objs=5):
    """
    Groups data at the image level by associating all object labels with their corresponding image pair.

    Returns:
        grouped_data: A list of dictionaries where each dictionary has:
            {
                'ego_frame': str,  # Path to the ego frame
                'exo_frame': str,  # Path to the exo frame
                'ego_labels': [list of object-specific label paths for the ego frame],
                'exo_labels': [list of object-specific label paths for the exo frame]
            }
    """
    grouped_data = []
    seen_pairs = set()  # Track unique (ego_frame, exo_frame) pairs

    # Create lookup dictionaries for labels using (take_name/cam_name/frame_number) as key
    ego_label_dict = defaultdict(list)
    exo_label_dict = defaultdict(list)
    # print(len(ego_label_paths), len(exo_label_paths))
    for label_path in ego_label_paths:
        parts = label_path.split('/')
        key = "/".join(parts[-2:])  # Extract take_name/cam_name/frame_number
        key=parts[-4]+'/'+key
        key=key.replace('_gnd.pt','')
        ego_label_dict[key].append(label_path)

    for label_path in exo_label_paths:
        parts = label_path.split('/')
        key = "/".join(parts[-2:])  # Extract take_name/cam_name/frame_number
        key=parts[-4]+'/'+key
        key=key.replace('_gnd.pt','')
        exo_label_dict[key].append(label_path)
    # print('ego_label_dict', (ego_label_dict))
    # Iterate over frame paths and collect corresponding labels
    for ego_frame_path, exo_frame_path in zip(ego_frame_paths, exo_frame_paths):
        frame_pair = (ego_frame_path, exo_frame_path)

        if frame_pair in seen_pairs:
            continue  # Skip duplicates
        seen_pairs.add(frame_pair)

        ego_key = "/".join(ego_frame_path.split('/')[-3:])  # Extract take_name/cam_name/frame_number
        ego_key = ego_key.replace('.jpg','')
        exo_key = "/".join(exo_frame_path.split('/')[-3:])  # Extract take_name/cam_name/frame_number
        exo_key = exo_key.replace('.jpg','')
        # need to do some extra work: ego may have more objects than one exo
        if len(ego_label_dict[ego_key]) == len(exo_label_dict[exo_key]):
            total_ego_labels = ego_label_dict.get(ego_key, [])
            total_exo_labels = exo_label_dict.get(exo_key, [])

            num_full_groups = len(total_ego_labels) // max_num_objs
            remainder = len(total_ego_labels) % max_num_objs

            for i in range(num_full_groups):
                grouped_data.append({
                    'ego_frame': ego_frame_path,
                    'exo_frame': exo_frame_path,
                    'ego_labels': total_ego_labels[i * max_num_objs: (i + 1) * max_num_objs],
                    'exo_labels': total_exo_labels[i * max_num_objs: (i + 1) * max_num_objs]
                })

            # If there are remaining objects, create one last group
            if remainder > 0:
                grouped_data.append({
                    'ego_frame': ego_frame_path,
                    'exo_frame': exo_frame_path,
                    'ego_labels': total_ego_labels[-remainder:],  # Last remaining objects (as a list)
                    'exo_labels': total_exo_labels[-remainder:]
                })
            
        else:
            # check common objs in both views
            ego_objs=[ego_label_path.split('/')[-3] for ego_label_path in ego_label_dict[ego_key]]
            exo_objs=[exo_label_path.split('/')[-3] for exo_label_path in exo_label_dict[exo_key]]
            # print("ego_objs", ego_objs)
            # print("exo_objs", exo_objs)
            common_objs=list(set(ego_objs).intersection(exo_objs))
            # print("common_objs", common_objs)
            cur_ego_label_paths=[]
            cur_exo_label_paths=[]
            for obj in common_objs:
                for ego_label_path in ego_label_dict[ego_key]:
                    if obj == ego_label_path.split('/')[-3]:
                        cur_ego_label_paths.append(ego_label_path)
                for exo_label_path in exo_label_dict[exo_key]:
                    if obj == exo_label_path.split('/')[-3]:
                        cur_exo_label_paths.append(exo_label_path)
            # print("cur_ego_label_paths", cur_ego_label_paths)
            # print("cur_exo_label_paths", cur_exo_label_paths)
            total_ego_labels = cur_ego_label_paths
            total_exo_labels = cur_exo_label_paths

            num_full_groups = len(total_ego_labels) // max_num_objs
            remainder = len(total_ego_labels) % max_num_objs

            for i in range(num_full_groups):
                grouped_data.append({
                    'ego_frame': ego_frame_path,
                    'exo_frame': exo_frame_path,
                    'ego_labels': total_ego_labels[i * max_num_objs: (i + 1) * max_num_objs],
                    'exo_labels': total_exo_labels[i * max_num_objs: (i + 1) * max_num_objs]
                })

            # If there are remaining objects, create one last group
            if remainder > 0:
                grouped_data.append({
                    'ego_frame': ego_frame_path,
                    'exo_frame': exo_frame_path,
                    'ego_labels': total_ego_labels[-remainder:],  # Last remaining objects (as a list)
                    'exo_labels': total_exo_labels[-remainder:]
                })

    return grouped_data
    #     # need to do some extra work: ego may have more objects than one exo
    #     if len(ego_label_dict[ego_key]) == len(exo_label_dict[exo_key]):
    #         grouped_data.append({
    #             'ego_frame': ego_frame_path,
    #             'exo_frame': exo_frame_path,
    #             'ego_labels': ego_label_dict.get(ego_key, []),
    #             'exo_labels': exo_label_dict.get(exo_key, [])
    #         })
            
    #     else:
    #         # check common objs in both views
    #         ego_objs=[ego_label_path.split('/')[-3] for ego_label_path in ego_label_dict[ego_key]]
    #         exo_objs=[exo_label_path.split('/')[-3] for exo_label_path in exo_label_dict[exo_key]]
    #         # print("ego_objs", ego_objs)
    #         # print("exo_objs", exo_objs)
    #         common_objs=list(set(ego_objs).intersection(exo_objs))
    #         # print("common_objs", common_objs)
    #         cur_ego_label_paths=[]
    #         cur_exo_label_paths=[]
    #         for obj in common_objs:
    #             for ego_label_path in ego_label_dict[ego_key]:
    #                 if obj == ego_label_path.split('/')[-3]:
    #                     cur_ego_label_paths.append(ego_label_path)
    #             for exo_label_path in exo_label_dict[exo_key]:
    #                 if obj == exo_label_path.split('/')[-3]:
    #                     cur_exo_label_paths.append(exo_label_path)
    #         # print("cur_ego_label_paths", cur_ego_label_paths)
    #         # print("cur_exo_label_paths", cur_exo_label_paths)
    #         grouped_data.append({
    #             'ego_frame': ego_frame_path,
    #             'exo_frame': exo_frame_path,
    #             'ego_labels': cur_ego_label_paths,
    #             'exo_labels': cur_exo_label_paths
    #         })


    # return grouped_data


PATH_PREFIX=DATA_INFO_ROOT
llava2_processed_text=torch.load(LLAVA_TEXT_TRAIN)
llava2_processed_text_test=torch.load(LLAVA_TEXT_TEST)
name_map=torch.load(NAME_MAP_PATH)
total_objs=list(name_map.keys())
# remove certain words
remove_labels=['person', 'wall', 'floor', 'camera', 'background', 'door', 'other item']
obj_to_rmv=[]
for key in total_objs:
    if any([remove_word in key for remove_word in remove_labels] ) or key == 'it':
        obj_to_rmv.append(key)
        del name_map[key]

new_max_region=torch.load(MAX_REGION_PATH)


def LoadImg(path) :
    return Image.open(path).convert('RGB')

class ImageEgoExo4DRelationMaskOnly(Dataset):

    def __init__(self, task, mode, split_ratio=None,step=1,max_num_objects=5):
        # if_task: split task, train model individually for each task
        # mother path
        self.step=step
        self.release_path=EGOEXO_RELEASE_ROOT
        self.frame_path=FRAME_PATH
        self.label_path=LABEL_PATH
        self.text_path=TEXT_FEAT_PATH

        self.nms_boxes_path=NMS_BOXES_PATH

        self.task_list=["cooking", "health", "music", "basketball", "bike", 'soccer', 'all']
        self.task=task
        self.mode=mode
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

        else:
            print('check dataset')
            # make dataset
            # total_info = {}
            # self.train_relation_takes, self.test_relation_takes, \
            #     self.train_take_per_task, self.test_take_per_task=\
            #     self.__scan__()
            # total_info['train_relation_takes']=self.train_relation_takes
            # total_info['test_relation_takes']=self.test_relation_takes
            # total_info['train_take_per_task']=self.train_take_per_task
            # total_info['test_take_per_task']=self.test_take_per_task
            # # save paths
            # torch.save(total_info, data_info_path)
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
                
        # apply step on objects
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
        
        # adding a group func to group each pair of images.
        self.grouped_data = group_by_image_level(self.ego_frame_list, self.exo_frame_list, self.ego_label_list, self.exo_label_list,max_num_objs=max_num_objects)
        
        # check if each pair have equal number of objects
        avg_num_ego_objects=0
        max_num_ego_objects=0
        for item in self.grouped_data:
            avg_num_ego_objects+=len(item['ego_labels'])
            if len(item['ego_labels'])>max_num_ego_objects:
                max_num_ego_objects=len(item['ego_labels'])
            if len(item['ego_labels']) != len(item['exo_labels']):
                print('unequal number of objects in the pair')
                print(item['ego_frame'])
                print(item['exo_frame'])
                print((item['ego_labels']))
                print((item['exo_labels']))
                exit()
          
        # output avg number of objects
        print('avg number of objects:', avg_num_ego_objects/len(self.grouped_data))
        print('max number of objects:', max_num_ego_objects)

        # apply subset on image level
        # self.grouped_data=self.grouped_data[::self.step]

        # # apply max number of objects
        # if max_num_objects is not None:
        #     new_grouped_data=[]
        #     for item in self.grouped_data:
        #         if len(item['ego_labels'])<=max_num_objects:
        #             new_grouped_data.append(item)
        #     self.grouped_data=new_grouped_data

        return None
    
    
    def __len__(self):
        return len(self.grouped_data)
    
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
        item = self.grouped_data[idx]  # Get the dictionary for the indexed pair
        
        ego_frame_path = item['ego_frame']
        exo_frame_path = item['exo_frame']
        ego_label_paths = item['ego_labels']  # List of ego label paths
        exo_label_paths = item['exo_labels']  # List of exo label paths

        ego_frame_path = to_dataset_path(ego_frame_path)
        exo_frame_path = to_dataset_path(exo_frame_path)
        ego_label_paths = [to_dataset_path(p) for p in ego_label_paths]
        exo_label_paths = [to_dataset_path(p) for p in exo_label_paths]

        # Load images
        ego_img = LoadImg(ego_frame_path)
        exo_img = LoadImg(exo_frame_path)
        
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        ego_frame = transform(ego_img)
        exo_frame = transform(exo_img)

        # Load multiple masks and classes, creating per-object regions
        def load_masks_and_regions(label_paths, frame_path, frame_size):
            masks = []
            classes = []
            regions = []

            for label_path in label_paths:
                try:
                    label_data = torch.load(label_path)
                except:
                    print(label_path)
                    exit()
                mask_rle = label_data['mask']
                class_label = label_data['class'].to(torch.float)

                if mask_rle is not None:
                    mask = torch.from_numpy(self.__rle_to_mask__(mask_rle[0])).to(torch.float)  # Convert RLE to mask
                else:
                    mask = torch.zeros(frame_size).to(torch.float)  # Empty mask if none exist
                
                masks.append(mask.unsqueeze(0))  # Add channel dimension
                classes.append(class_label)

                # Create object-specific region mask
                region_mask = torch.ones(1, *frame_size)

                original_frame_path = frame_path.replace(
                    PROCESSED_ROOT, LEGACY_PATH_PREFIX
                )
                if original_frame_path in new_max_region.keys():
                    [x1_min, y1_min, x2_max, y2_max] = new_max_region[original_frame_path][0].long()
                    temp_box = torch.zeros(*frame_size)
                    temp_box[y1_min:y2_max, x1_min:x2_max] = 1.
                    mask_box_and = torch.bitwise_and(mask.long(), temp_box.long())
                    
                    # If the object mask is completely within the bounding region
                    if torch.sum(mask_box_and) == torch.sum(mask):
                        region_mask[:, :y1_min, :] = 0.
                        region_mask[:, y2_max:, :] = 0.
                        region_mask[:, :, :x1_min] = 0.
                        region_mask[:, :, x2_max:] = 0.

                regions.append(region_mask)

            # Handle case where no objects are present in the frame
            if len(masks) == 0:
                masks.append(torch.zeros(frame_size).unsqueeze(0).to(torch.float))  # Default empty mask
                classes.append(torch.tensor(0.0))  # Default class
                regions.append(torch.ones(1, *frame_size))  # Default full region

            return torch.cat(masks, dim=0), torch.stack(classes), torch.cat(regions, dim=0)

        ego_mask, ego_class, region_ego = load_masks_and_regions(ego_label_paths, ego_frame_path, ego_frame.shape[1:])
        exo_mask, exo_class, region_exo = load_masks_and_regions(exo_label_paths, exo_frame_path, exo_frame.shape[1:])

        # Generate unique names for each object in the frame
        def get_mask_names(label_paths):
            mask_names = []
            for label_path in label_paths:
                mask_name = copy.copy(label_path)
                mask_name = mask_name.replace(self.label_path, '')
                mask_name = mask_name.replace('_gnd.pt', '')
                mask_name = mask_name.replace('/', '&')
                mask_names.append(mask_name)
            return mask_names

        ego_mask_names = get_mask_names(ego_label_paths)
        exo_mask_names = get_mask_names(exo_label_paths)
        
        # get text features
        ego_txt_feat=[]
        exo_txt_feat=[]

        ego_text=[]
        exo_text=[]
        if self.mode=='train':
            # get path back
            ego_frame_name = ego_frame_path.replace(PROCESSED_ROOT, LEGACY_PATH_PREFIX)
            exo_frame_name = exo_frame_path.replace(PROCESSED_ROOT, LEGACY_PATH_PREFIX)
            if ego_frame_name in llava2_processed_text.keys() and exo_frame_name in llava2_processed_text.keys():
                ego_text=list(set(llava2_processed_text[ego_frame_name].split('.')))
                exo_text=list(set(llava2_processed_text[exo_frame_name].split('.')))

        elif self.mode=='test':
            if ego_frame_path in llava2_processed_text_test.keys() and exo_frame_path in llava2_processed_text_test.keys():
                ego_text=list(set(llava2_processed_text_test[ego_frame_path].split('.')))
                exo_text=list(set(llava2_processed_text_test[exo_frame_path].split('.')))
        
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
            ego_txt_feat=torch.mean(ego_txt_feat,dim=0).view(1,512)
        else:
            ego_txt_feat=torch.zeros(1,512)

        if len(exo_txt_feat)>0:
            exo_txt_feat=torch.stack(exo_txt_feat)
            exo_txt_feat=torch.mean(exo_txt_feat,dim=0).view(1,512)
        else:
            exo_txt_feat=torch.zeros(1,512)

        return {
            'ego_frame': ego_frame,
            'exo_frame': exo_frame,
            'ego_mask': ego_mask,  # Shape: (num_objects, H, W)
            'exo_mask': exo_mask,  # Shape: (num_objects, H, W)
            'ego_class': ego_class,  # Shape: (num_objects,)
            'exo_class': exo_class,  # Shape: (num_objects,)
            'region_ego': region_ego,  # Shape: (num_objects, H, W)
            'region_exo': region_exo,  # Shape: (num_objects, H, W)
            'ego_mask_names': ego_mask_names,
            'exo_mask_names': exo_mask_names,
            'ego_txt_feat': ego_txt_feat,
            'exo_txt_feat': exo_txt_feat
        }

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

        return None

if __name__ ==  "__main__":
    # full text
    full_text=torch.load(LLAVA_TEXT_FULL)
    print(list(full_text.keys())[:10])
    gpt_text=torch.load(GPT_TEXT)
    print(list(gpt_text.keys())[:10])

    train_dataset=ImageEgoExo4DRelationMaskOnly('all',mode='train',step=1,max_num_objects=5)
    group_data=train_dataset.grouped_data
    has_gpt=0
    has_full=0
    total_frames=[]
    for pair in group_data:
        ego_frame=pair['ego_frame'].replace(LEGACY_PATH_PREFIX,PROCESSED_ROOT)
        exo_frame=pair['exo_frame'].replace(LEGACY_PATH_PREFIX,PROCESSED_ROOT)
        total_frames.append(ego_frame)
        total_frames.append(exo_frame)
    # unique
    total_frames=list(set(total_frames))
    for frame in total_frames:
        # print(frame)
        if frame in full_text.keys():
            has_full+=1
        if frame in gpt_text.keys():
            has_gpt+=1
    print('total frames:', len(total_frames))
    print('frames with full text:', has_full)
    print('frames with gpt text:', has_gpt)
    
