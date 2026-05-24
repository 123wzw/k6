import torch
import torch.optim as optim
import os
import numpy as np
from models.nerf import MaterialNeRF, render_rays, get_rays, load_images_from_folder, create_spiral_poses


class NeRFTrainer:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu', 
                 use_hash_encoding=True,
                 anti_floater_weight=0.01,
                 tv_weight=0.001,
                 sparsity_weight=0.0001):
        self.device = device
        self.use_hash_encoding = use_hash_encoding
        self.anti_floater_weight = anti_floater_weight
        self.tv_weight = tv_weight
        self.sparsity_weight = sparsity_weight
        
        self.model = MaterialNeRF(use_hash_encoding=use_hash_encoding).to(device)
        self.optimizer = None
        self.H = 128
        self.W = 128
        self.focal = 128.0
        
        self.num_samples = 64
    
    def load_data(self, data_folder):
        images, poses = load_images_from_folder(data_folder, img_size=(self.H, self.W))
        return images.to(self.device), poses.to(self.device)
    
    def train_step(self, images, poses, num_rays=1024):
        self.optimizer.zero_grad()
        
        img_idx = torch.randint(0, images.shape[0], (1,)).item()
        target_img = images[img_idx]
        pose = poses[img_idx]
        
        rays_o, rays_d = get_rays(self.H, self.W, self.focal, pose)
        rays_o = rays_o.reshape(-1, 3)
        rays_d = rays_d.reshape(-1, 3)
        target_pixels = target_img.reshape(-1, 3)
        
        select_indices = torch.randperm(rays_o.shape[0])[:num_rays]
        select_rays_o = rays_o[select_indices]
        select_rays_d = rays_d[select_indices]
        select_pixels = target_pixels[select_indices]
        
        rgb, _, _, _, aux_losses = render_rays(
            self.model, select_rays_o, select_rays_d, 
            near=2.0, far=6.0, num_samples=self.num_samples, 
            device=self.device, return_aux=True, apply_anti_floater=True
        )
        
        rgb_loss = torch.mean((rgb - select_pixels) ** 2)
        
        floater_loss = aux_losses['floater'] * self.anti_floater_weight
        tv_loss = aux_losses['tv'] * self.tv_weight
        sparsity_loss = aux_losses['sparsity'] * self.sparsity_weight
        
        total_loss = rgb_loss + floater_loss + tv_loss + sparsity_loss
        
        total_loss.backward()
        
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        
        self.optimizer.step()
        
        return {
            'total': total_loss.item(),
            'rgb': rgb_loss.item(),
            'floater': floater_loss.item(),
            'tv': tv_loss.item(),
            'sparsity': sparsity_loss.item()
        }
    
    def train(self, data_folder, num_epochs=500, lr=1e-2, progress_callback=None):
        images, poses = self.load_data(data_folder)
        
        if self.use_hash_encoding:
            hash_params = list(self.model.hash_encoding.parameters())
            other_params = [p for n, p in self.model.named_parameters() if 'hash_encoding' not in n]
            
            self.optimizer = optim.Adam([
                {'params': hash_params, 'lr': lr * 10},
                {'params': other_params, 'lr': lr}
            ])
        else:
            self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=num_epochs, eta_min=lr * 0.01
        )
        
        losses = []
        for epoch in range(num_epochs):
            loss_dict = self.train_step(images, poses)
            losses.append(loss_dict)
            scheduler.step()
            
            if progress_callback and (epoch + 1) % 10 == 0:
                progress = (epoch + 1) / num_epochs * 100
                recent_losses = losses[-50:]
                avg_rgb_loss = np.mean([l['rgb'] for l in recent_losses])
                progress_callback(epoch + 1, num_epochs, progress, avg_rgb_loss)
        
        return losses
    
    def save_checkpoint(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'H': self.H,
            'W': self.W,
            'focal': self.focal,
            'use_hash_encoding': self.use_hash_encoding,
            'num_samples': self.num_samples
        }, path)
    
    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.use_hash_encoding = checkpoint.get('use_hash_encoding', True)
        self.model = MaterialNeRF(use_hash_encoding=self.use_hash_encoding).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.H = checkpoint.get('H', 128)
        self.W = checkpoint.get('W', 128)
        self.focal = checkpoint.get('focal', 128.0)
        self.num_samples = checkpoint.get('num_samples', 64)
    
    def render_view(self, pose, material_params=None):
        """
        渲染视图，支持材质参数实时编辑
        material_params: {ao_strength, metallic, roughness}
        """
        self.model.eval()
        with torch.no_grad():
            rays_o, rays_d = get_rays(self.H, self.W, self.focal, pose)
            rays_o = rays_o.reshape(-1, 3)
            rays_d = rays_d.reshape(-1, 3)
            
            chunk_size = 4096
            rgb_chunks = []
            
            for i in range(0, rays_o.shape[0], chunk_size):
                chunk_rays_o = rays_o[i:i + chunk_size]
                chunk_rays_d = rays_d[i:i + chunk_size]
                
                rgb, depth, _ = render_rays(
                    self.model, chunk_rays_o, chunk_rays_d,
                    near=2.0, far=6.0, num_samples=self.num_samples, 
                    device=self.device, apply_anti_floater=False,
                    material_params=material_params
                )
                rgb_chunks.append(rgb.cpu())
            
            rgb = torch.cat(rgb_chunks, dim=0)
            rgb = rgb.reshape(self.H, self.W, 3).numpy()
            
            rgb = np.clip(rgb, 0, 1)
            
        return (rgb * 255).astype(np.uint8)
    
    def render_spiral_video(self, num_frames=20, material_params=None):
        poses = create_spiral_poses(radius=4.0, num_poses=num_frames)
        frames = []
        
        for pose in poses:
            frame = self.render_view(pose, material_params=material_params)
            frames.append(frame)
        
        return frames
