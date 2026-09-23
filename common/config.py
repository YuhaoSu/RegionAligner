r"""config"""
import argparse

def parse_opts():
    r"""arguments"""
    parser = argparse.ArgumentParser(description='RegionAligner: Bridging Ego-Exo Views for Object Correspondence via Unified Text-Visual Learning')

    # common
    parser.add_argument('--datapath', type=str, default='./datasets')
    parser.add_argument('--benchmark', type=str, default='pascal', choices=['pascal', 'coco', 'fss'])
    parser.add_argument('--fold', type=int, default=0, choices=[0, 1, 2, 3])
    parser.add_argument('--bsz', type=int, default=20)
    parser.add_argument('--nworker', type=int, default=8)
    parser.add_argument('--backbone', type=str, default='swin', choices=['resnet50', 'resnet101', 'swin'])
    # Swin-B ImageNet-22k->1k weights, see README "Prepare backbones".
    parser.add_argument('--feature_extractor_path', type=str,
                        default='./backbones/swin_base_patch4_window12_384_22kto1k.pth')

    parser.add_argument('--text_fuser_path', type=str, default=None,
                        help='checkpoint of the MultiScaleTextFuser (cross-attention text-visual fusion)')
    parser.add_argument('--logpath', type=str, default='./logs')

    # for train
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--nepoch', type=int, default=1000)
    parser.add_argument('--local_rank', default=0, type=int, help='node rank for distributed training')
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                        help='directory the per-epoch visual / fuser checkpoints are written to')
    parser.add_argument('--exp_name', type=str, default='regionaligner',
                        help='prefix of the saved checkpoint file names')
    parser.add_argument('--train_step', type=int, default=1,
                        help='stride over the training frame pairs (1 = full training set, 10 = 10%% subset used for ablations)')
    parser.add_argument('--val_step', type=int, default=250,
                        help='stride over the held-out training frame pairs used for monitoring')
    parser.add_argument('--test_step', type=int, default=75,
                        help='stride over the validation frame pairs used for monitoring')
    parser.add_argument('--max_num_objects', type=int, default=5,
                        help='max number of co-visible objects grouped into one training sample')

    # for test
    # COCO-pretrained DCAMA weights used to initialise the correspondence backbone.
    parser.add_argument('--load', type=str, default='./coco-20i/swin_fold0.pt')
    parser.add_argument('--nshot', type=int, default=1)
    parser.add_argument('--visualize', action='store_true')
    parser.add_argument('--vispath', type=str, default='./vis')
    parser.add_argument('--use_original_imgsize', action='store_true')

    args = parser.parse_args()
    return args
