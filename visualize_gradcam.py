
import os
import cv2
import torch
import torch.nn as nn
import numpy as np
import argparse
import glob
from tqdm import tqdm
from config import cfg
from model import make_model
from pytorch_grad_cam import GradCAM, EigenCAM
from pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image

def reshape_transform(tensor, height, width):
    # tensor: [B, N, C]
    # N = H*W + 1 (cls_token)
    # Remove cls_token
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
    # Bring channels to first
    result = result.transpose(2, 3).transpose(1, 2)
    return result

class SimilarityTarget:
    def __init__(self, target_feature):
        self.target_feature = target_feature

    def __call__(self, model_output):
        if self.target_feature.dim() == 1:
            self.target_feature = self.target_feature.unsqueeze(0)
        
        # Cosine similarity
        cos = nn.CosineSimilarity(dim=1, eps=1e-6)
        return cos(model_output, self.target_feature)

def load_and_preprocess(img_path, img_height, img_width, mean, std):
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image not found: {img_path}")
        
    img = cv2.imread(img_path, 1)
    if img is None:
            raise ValueError(f"Could not read image: {img_path}")
    img = img[:, :, ::-1] # BGR to RGB
    img_resized = cv2.resize(img, (img_width, img_height))
    img_float = np.float32(img_resized) / 255
    input_tensor = preprocess_image(img_float, mean=mean, std=std)
    return img, img_float, input_tensor

def main():
    parser = argparse.ArgumentParser(description="Grad-CAM for TransReID")
    parser.add_argument("--config_file", default="", help="path to config file", type=str)
    parser.add_argument("opts", help="Modify config options using the command-line", default=None, nargs=argparse.REMAINDER)
    parser.add_argument("--source_img", help="Path to the source (query) image", required=True)
    parser.add_argument("--target_img", help="Path to a specific target image (optional)", default=None)
    parser.add_argument("--gallery_dir", help="Directory containing similar images to search", default=None)
    parser.add_argument("--output_path", help="Path to save the result (prefix for retrieval)", default="gradcam_result")
    parser.add_argument("--use_cpu", action='store_true', help="Use CPU")
    parser.add_argument("--weight", help="Path to the trained model weight", default="")
    parser.add_argument("--similarity_threshold", type=float, default=0.8, help="Threshold for saving images")
    parser.add_argument("--limit", type=int, default=3, help="Max number of images to save")
    parser.add_argument("--method", type=str, default="gradcam", choices=["gradcam", "eigencam"], help="Visualization Method")

    args = parser.parse_args()

    # Load config
    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    else:
        print("Warning: No config file provided. Defaults will be used (ResNet50).")
        
    cfg.merge_from_list(args.opts)
    
    # Overwrite weight if provided arg
    if args.weight != "":
        cfg.TEST.WEIGHT = args.weight
    
    # Force disable loading ImageNet pretrain from config path
    cfg.MODEL.PRETRAIN_CHOICE = 'self'
        
    cfg.freeze()

    if cfg.TEST.WEIGHT == "":
        print("Error: No model weight provided. Please use --weight or set TEST.WEIGHT via opts.")
        return

    # Determine Device
    device = "cuda" if torch.cuda.is_available() and not args.use_cpu else "cpu"
    print(f"Using device: {device}")

    # Infer num_classes from checkpoint
    checkpoint_path = cfg.TEST.WEIGHT
    num_classes = 751 # Default
    
    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from {checkpoint_path}")
        try:
            ckpt = torch.load(checkpoint_path, map_location='cpu')
            state_dict = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
            
            if 'classifier.weight' in state_dict:
                num_classes = state_dict['classifier.weight'].shape[0]
            elif 'module.classifier.weight' in state_dict:
                 num_classes = state_dict['module.classifier.weight'].shape[0]
            print(f"Inferred num_classes: {num_classes}")
        except Exception as e:
            print(f"Warning: Could not infer num_classes: {e}")

    # Build Model
    model = make_model(cfg, num_class=num_classes, camera_num=0, view_num=0)
    model.load_param(cfg.TEST.WEIGHT)
    model.to(device)
    model.eval()

    # Configs for preprocessing
    img_height, img_width = cfg.INPUT.SIZE_TEST
    mean = cfg.INPUT.PIXEL_MEAN
    std = cfg.INPUT.PIXEL_STD

    # Helper for preprocessing
    def get_input(path):
        return load_and_preprocess(path, img_height, img_width, mean, std)

    # Process Source Image
    rgb_source, float_source, tensor_source = get_input(args.source_img)
    tensor_source = tensor_source.to(device)

    # Calculate Source Feature
    with torch.no_grad():
        source_feature = model(tensor_source)

    # Target Layer selection logic
    if cfg.MODEL.JPM:
        print("JPM enabled: Targeting model.b1[0].norm1")
        if hasattr(model, 'b1'):
             target_layers = [model.b1[0].norm1]
        else:
             raise ValueError("JPM is True but model.b1 not found.")
    else:
        if hasattr(model, 'base') and hasattr(model.base, 'blocks'):
            target_layers = [model.base.blocks[-1].norm1]
        else:
            raise ValueError("Could not find target layers. Is this a ViT model?")

    # Setup Reshape Transform
    if hasattr(model, 'base') and hasattr(model.base, 'patch_embed') and hasattr(model.base.patch_embed, 'num_y'):
        grid_h = model.base.patch_embed.num_y
        grid_w = model.base.patch_embed.num_x
    else:
        grid_h = img_height // 16
        grid_w = img_width // 16
    print(f"Grid Size for Grad-CAM: {grid_h}x{grid_w}")

    tsfm = lambda t: reshape_transform(t, height=grid_h, width=grid_w)

    # Init CAM Method
    print(f"Using Method: {args.method}")
    if args.method == "eigencam":
        cam = EigenCAM(model=model, target_layers=target_layers, reshape_transform=tsfm)
    else:
        cam = GradCAM(model=model, target_layers=target_layers, reshape_transform=tsfm)

    # Helper to run cam
    def run_cam(input_tensor, targets):
        if args.method == "eigencam":
            # EigenCAM usually ignores targets, but passing them doesn't hurt.
            # It calculates PC1 of activations.
            return cam(input_tensor=input_tensor, targets=targets)[0, :]
        else:
            return cam(input_tensor=input_tensor, targets=targets)[0, :]

    # Mode 1: Single Target Image
    if args.target_img:
        print(f"Processing single target image: {args.target_img}")
        rgb_target, float_target, tensor_target = get_input(args.target_img)
        tensor_target = tensor_target.to(device)
        
        with torch.no_grad():
            target_feature_vec = model(tensor_target)
        
        # Sim between source and target
        sim = torch.nn.CosineSimilarity(dim=1)(source_feature, target_feature_vec).item()
        print(f"Similarity: {sim:.4f}")

        # GradCAM on Source (using Target feature)
        targets_source = [SimilarityTarget(target_feature_vec)]
        cam_source = run_cam(tensor_source, targets_source)
        vis_source = show_cam_on_image(float_source, cam_source, use_rgb=True)

        # GradCAM on Target (using Source feature)
        targets_target = [SimilarityTarget(source_feature)]
        cam_target = run_cam(tensor_target, targets_target)
        vis_target = show_cam_on_image(float_target, cam_target, use_rgb=True)

        # Hstack
        combined = np.hstack((vis_source, vis_target))
        
        # Save
        ext = args.output_path if args.output_path.endswith('.jpg') else args.output_path + ".jpg"
        cv2.imwrite(ext, cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
        print(f"Saved result to {ext}")

    # Mode 2: Gallery Retrieval
    elif args.gallery_dir:
        print(f"Searching in gallery: {args.gallery_dir}")
        print(f"Threshold: > {args.similarity_threshold}")
        print(f"Limit: {args.limit}")

        image_list = glob.glob(os.path.join(args.gallery_dir, "*.jpg"))
        if not image_list:
            print("No .jpg images found in gallery dir.")
            return

        count = 0
        
        for img_path in tqdm(image_list):
            if count >= args.limit:
                break
                
            try:
                rgb_gallery, float_gallery, tensor_gallery = get_input(img_path)
                tensor_gallery = tensor_gallery.to(device)

                with torch.no_grad():
                    gallery_feature = model(tensor_gallery)
                    
                sim = torch.nn.CosineSimilarity(dim=1)(source_feature, gallery_feature).item()

                if sim > args.similarity_threshold:
                    tqdm.write(f"Found match: {sim:.4f} - {os.path.basename(img_path)}")
                    
                    # GradCAM on Source
                    targets_source = [SimilarityTarget(gallery_feature)]
                    cam_source = run_cam(tensor_source, targets_source)
                    vis_source = show_cam_on_image(float_source, cam_source, use_rgb=True)

                    # GradCAM on Gallery Match
                    targets_gallery = [SimilarityTarget(source_feature)]
                    cam_gallery = run_cam(tensor_gallery, targets_gallery)
                    vis_gallery = show_cam_on_image(float_gallery, cam_gallery, use_rgb=True)

                    # Combine
                    combined = np.hstack((vis_source, vis_gallery))
                    
                    # Put similarity text
                    cv2.putText(combined, f"Sim: {sim:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    
                    # Save
                    base_name = args.output_path.replace('.jpg', '')
                    save_name = f"{base_name}_match_{count+1}_{sim:.3f}.jpg"
                    cv2.imwrite(save_name, cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
                    
                    count += 1
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                continue
        
        print(f"Search matched {count} images.")

    else:
        print("Error: Please provide either --target_img or --gallery_dir")

if __name__ == "__main__":
    main()
