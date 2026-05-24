import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class HashEncoding(nn.Module):
    """
    Instant-NGP 风格的多分辨率哈希编码
    """
    def __init__(self, 
                 num_levels=12,
                 level_dim=2,
                 base_resolution=16,
                 log2_hashmap_size=15,
                 per_level_scale=1.5):
        super().__init__()
        
        self.num_levels = num_levels
        self.level_dim = level_dim
        self.base_resolution = base_resolution
        self.log2_hashmap_size = log2_hashmap_size
        self.per_level_scale = per_level_scale
        self.hashmap_size = 2 ** log2_hashmap_size
        
        self.offsets = []
        offset = 0
        for i in range(num_levels):
            res = int(base_resolution * (per_level_scale ** i))
            level_size = min(res ** 3, self.hashmap_size)
            self.offsets.append(offset)
            offset += level_size
        
        self.embeddings = nn.Parameter(torch.empty(offset, level_dim))
        nn.init.uniform_(self.embeddings, -1e-4, 1e-4)
        
        self.register_buffer('primes', torch.tensor([1, 2654435761, 805459861], dtype=torch.long))
    
    def hash_function(self, coords):
        coords = coords * self.primes.to(coords.device)
        hash_vals = (coords[..., 0] ^ coords[..., 1] ^ coords[..., 2]) % self.hashmap_size
        return hash_vals
    
    def forward(self, x):
        x = x * 0.5 + 0.5
        
        output = []
        for i in range(self.num_levels):
            res = int(self.base_resolution * (self.per_level_scale ** i))
            level_size = min(res ** 3, self.hashmap_size)
            offset = self.offsets[i]
            
            x_scaled = x * (res - 1)
            x_floor = torch.floor(x_scaled)
            x_frac = x_scaled - x_floor
            
            x0 = x_floor.long()
            x1 = x0 + 1
            
            v000 = x0
            v100 = torch.stack([x1[..., 0], x0[..., 1], x0[..., 2]], dim=-1)
            v010 = torch.stack([x0[..., 0], x1[..., 1], x0[..., 2]], dim=-1)
            v110 = torch.stack([x1[..., 0], x1[..., 1], x0[..., 2]], dim=-1)
            v001 = torch.stack([x0[..., 0], x0[..., 1], x1[..., 2]], dim=-1)
            v101 = torch.stack([x1[..., 0], x0[..., 1], x1[..., 2]], dim=-1)
            v011 = torch.stack([x0[..., 0], x1[..., 1], x1[..., 2]], dim=-1)
            v111 = x1
            
            vertices = torch.stack([v000, v100, v010, v110, v001, v101, v011, v111], dim=-2)
            
            if level_size == res ** 3:
                indices = (vertices[..., 0] * res + vertices[..., 1]) * res + vertices[..., 2]
            else:
                indices = self.hash_function(vertices)
            
            indices = torch.clamp(indices, 0, level_size - 1) + offset
            feats = self.embeddings[indices]
            
            fx = x_frac[..., 0:1]
            fy = x_frac[..., 1:2]
            fz = x_frac[..., 2:3]
            
            c00 = feats[..., 0, :] * (1 - fx) + feats[..., 1, :] * fx
            c01 = feats[..., 2, :] * (1 - fx) + feats[..., 3, :] * fx
            c10 = feats[..., 4, :] * (1 - fx) + feats[..., 5, :] * fx
            c11 = feats[..., 6, :] * (1 - fx) + feats[..., 7, :] * fx
            
            c0 = c00 * (1 - fy) + c01 * fy
            c1 = c10 * (1 - fy) + c11 * fy
            
            c = c0 * (1 - fz) + c1 * fz
            
            output.append(c)
        
        return torch.cat(output, dim=-1)


class PositionalEncoding(nn.Module):
    def __init__(self, num_freqs=4, log_sampling=True):
        super().__init__()
        self.num_freqs = num_freqs
        self.log_sampling = log_sampling
        
        if log_sampling:
            self.freq_bands = 2.0 ** torch.linspace(0.0, num_freqs - 1, num_freqs)
        else:
            self.freq_bands = torch.linspace(2.0 ** 0.0, 2.0 ** (num_freqs - 1), num_freqs)
    
    def forward(self, x):
        if self.freq_bands.device != x.device:
            self.freq_bands = self.freq_bands.to(x.device)
        
        encoded = []
        for freq in self.freq_bands:
            encoded.append(torch.sin(x * freq))
            encoded.append(torch.cos(x * freq))
        return torch.cat(encoded, dim=-1)


class MaterialNeRF(nn.Module):
    """
    支持材质属性编辑的 NeRF 模型
    输出: RGB、密度、法线、基础颜色、金属度、粗糙度
    """
    def __init__(self, 
                 num_layers=3, 
                 hidden_dim=64,
                 use_hash_encoding=True,
                 num_freqs_dir=2):
        super().__init__()
        
        self.use_hash_encoding = use_hash_encoding
        
        if use_hash_encoding:
            self.hash_encoding = HashEncoding(
                num_levels=12,
                level_dim=2,
                base_resolution=16,
                log2_hashmap_size=15,
                per_level_scale=1.5
            )
            xyz_dim = 12 * 2
        else:
            self.pos_encoding_xyz = PositionalEncoding(num_freqs=4)
            xyz_dim = 3 * 2 * 4
        
        self.pos_encoding_dir = PositionalEncoding(num_freqs_dir)
        dir_dim = 3 * 2 * num_freqs_dir
        
        self.density_net = nn.Sequential(
            nn.Linear(xyz_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        self.sigma_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus(beta=100)
        )
        
        self.normal_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 3)
        )
        
        self.albedo_head = nn.Sequential(
            nn.Linear(hidden_dim + dir_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 3),
            nn.Sigmoid()
        )
        
        self.material_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 2),
            nn.Sigmoid()
        )
        
        self.rgb_head = nn.Sequential(
            nn.Linear(hidden_dim + dir_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 3),
            nn.Sigmoid()
        )
    
    def forward(self, xyz, directions=None):
        if self.use_hash_encoding:
            xyz_encoded = self.hash_encoding(xyz)
        else:
            xyz_encoded = self.pos_encoding_xyz(xyz)
        
        features = self.density_net(xyz_encoded)
        
        sigma = self.sigma_head(features)
        
        normal = self.normal_head(features)
        normal = normal / (torch.norm(normal, dim=-1, keepdim=True) + 1e-8)
        
        material = self.material_head(features)
        metallic = material[..., 0:1]
        roughness = material[..., 1:2]
        
        if directions is not None:
            directions = directions / (torch.norm(directions, dim=-1, keepdim=True) + 1e-8)
            dir_encoded = self.pos_encoding_dir(directions)
            
            albedo_input = torch.cat([features, dir_encoded], dim=-1)
            albedo = self.albedo_head(albedo_input)
            
            rgb_input = torch.cat([features, dir_encoded], dim=-1)
            rgb = self.rgb_head(rgb_input)
        else:
            albedo = torch.zeros(features.shape[0], 3, device=features.device)
            rgb = torch.zeros(features.shape[0], 3, device=features.device)
        
        return {
            'rgb': rgb,
            'sigma': sigma,
            'normal': normal,
            'albedo': albedo,
            'metallic': metallic,
            'roughness': roughness
        }


def compute_ao(normal, depth, kernel_size=5):
    """
    计算简化的环境光遮蔽
    """
    batch_size = normal.shape[0]
    H = W = int(np.sqrt(batch_size))
    
    normal_img = normal.reshape(H, W, 3).permute(2, 0, 1).unsqueeze(0)
    depth_img = depth.reshape(1, 1, H, W)
    
    depth_blur = F.avg_pool2d(depth_img, kernel_size, stride=1, padding=kernel_size//2)
    
    depth_diff = depth_img - depth_blur
    ao = torch.sigmoid(-depth_diff * 10.0)
    
    return ao.squeeze().reshape(batch_size)


def apply_material_editing(rgb, normal, albedo, metallic_pred, roughness_pred, 
                           ao_strength=0.0, metallic_override=None, roughness_override=None):
    """
    实时材质编辑合成
    """
    metallic = metallic_override if metallic_override is not None else metallic_pred
    roughness = roughness_override if roughness_override is not None else roughness_pred
    
    N = normal
    V = torch.tensor([0, 0, -1.0], device=normal.device)
    V = V.expand_as(N)
    
    NdotV = torch.sum(N * V, dim=-1, keepdim=True).clamp(min=0.1)
    
    F0 = 0.04 * (1 - metallic) + albedo * metallic
    fresnel = F0 + (1 - F0) * torch.pow(1 - NdotV, 5.0)
    
    specular = fresnel * (1.0 - roughness * 0.5)
    diffuse = albedo * (1 - metallic) * (1 - fresnel)
    
    final_rgb = diffuse + specular * 0.5
    
    if ao_strength > 0:
        ao = 1.0 - ao_strength * 0.5
        depth_ao = torch.sigmoid((N[..., 2] + 0.5) * 2.0)
        ao_factor = (ao * depth_ao[..., None]).clamp(0.3, 1.0)
        final_rgb = final_rgb * ao_factor
    
    original_luminance = torch.mean(rgb, dim=-1, keepdim=True)
    new_luminance = torch.mean(final_rgb, dim=-1, keepdim=True)
    final_rgb = final_rgb * (original_luminance / (new_luminance + 1e-8) * 0.5 + 0.5)
    
    return torch.clamp(final_rgb, 0.0, 1.0)


def compute_floater_loss(weights, num_samples):
    weights_sum = weights.sum(dim=-1, keepdim=True) + 1e-8
    weights_normalized = weights / weights_sum
    
    entropy = -torch.sum(weights_normalized * torch.log(weights_normalized + 1e-8), dim=-1)
    max_entropy = torch.log(torch.tensor(num_samples, dtype=torch.float32, device=weights.device))
    entropy_loss = entropy / max_entropy
    
    return torch.mean(entropy_loss)


def compute_tv_loss(sigma, dists):
    sigma_diff = sigma[..., 1:] - sigma[..., :-1]
    dists_avg = (dists[..., 1:] + dists[..., :-1]) / 2.0
    tv = torch.abs(sigma_diff) / (dists_avg + 1e-6)
    return torch.mean(tv)


def compute_sparsity_loss(sigma):
    return torch.mean(torch.abs(sigma))


def render_rays(model, rays_o, rays_d, near=2.0, far=6.0, num_samples=64, 
                device='cuda', return_aux=False, apply_anti_floater=True,
                material_params=None):
    """
    支持材质参数编辑的光线渲染
    material_params: {ao_strength, metallic, roughness}
    """
    rays_o = rays_o.to(device)
    rays_d = rays_d.to(device)
    
    batch_size = rays_o.shape[0]
    
    t_vals = torch.linspace(near, far, num_samples, device=device)
    t_vals = t_vals.expand(batch_size, num_samples)
    
    mids = 0.5 * (t_vals[..., 1:] + t_vals[..., :-1])
    upper = torch.cat([mids, t_vals[..., -1:]], -1)
    lower = torch.cat([t_vals[..., :1], mids], -1)
    t_rand = torch.rand(t_vals.shape, device=device) * 0.8 + 0.1
    t_vals = lower + (upper - lower) * t_rand
    
    pts = rays_o[..., None, :] + rays_d[..., None, :] * t_vals[..., :, None]
    pts_flat = pts.reshape(-1, 3)
    
    viewdirs = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
    viewdirs = viewdirs[..., None, :].expand(pts.shape)
    viewdirs_flat = viewdirs.reshape(-1, 3)
    
    outputs = model(pts_flat, viewdirs_flat)
    
    rgb_flat = outputs['rgb']
    sigma_flat = outputs['sigma']
    normal_flat = outputs['normal']
    albedo_flat = outputs['albedo']
    metallic_flat = outputs['metallic']
    roughness_flat = outputs['roughness']
    
    if material_params is not None:
        rgb_flat = apply_material_editing(
            rgb_flat, normal_flat, albedo_flat, 
            metallic_flat, roughness_flat,
            ao_strength=material_params.get('ao_strength', 0.0),
            metallic_override=material_params.get('metallic'),
            roughness_override=material_params.get('roughness')
        )
    
    rgb = rgb_flat.reshape(batch_size, num_samples, 3)
    sigma = sigma_flat.reshape(batch_size, num_samples)
    
    dists = t_vals[..., 1:] - t_vals[..., :-1]
    dists = torch.cat([dists, torch.tensor([1e10], device=device).expand(batch_size, 1)], -1)
    
    if apply_anti_floater:
        dists = dists * (1.0 + 0.1 * torch.rand_like(dists))
    
    alpha = 1.0 - torch.exp(-sigma * dists)
    
    transmittance = torch.cumprod(torch.cat([torch.ones((batch_size, 1), device=device), 1.0 - alpha + 1e-10], -1), -1)
    weights = alpha * transmittance[..., :-1]
    
    rgb_map = torch.sum(weights[..., None] * rgb, -2)
    
    depth_map = torch.sum(weights * t_vals, -1)
    acc_map = torch.sum(weights, -1)
    
    if return_aux:
        aux_losses = {}
        aux_losses['floater'] = compute_floater_loss(weights, num_samples)
        aux_losses['tv'] = compute_tv_loss(sigma, dists)
        aux_losses['sparsity'] = compute_sparsity_loss(sigma)
        return rgb_map, depth_map, acc_map, weights, aux_losses
    
    return rgb_map, depth_map, acc_map


def get_rays(H, W, focal, c2w):
    i, j = torch.meshgrid(torch.arange(W), torch.arange(H), indexing='xy')
    directions = torch.stack([(i - W * 0.5) / focal, -(j - H * 0.5) / focal, -torch.ones_like(i)], -1).float()
    
    rays_d = torch.sum(directions[..., None, :] * c2w[:3, :3], -1)
    rays_o = c2w[:3, -1].expand(rays_d.shape)
    return rays_o, rays_d


def create_spiral_poses(radius=4.0, num_poses=40):
    poses = []
    for theta in np.linspace(0, 2 * np.pi, num_poses + 1)[:-1]:
        c2w = np.eye(4)
        c2w[0, 3] = radius * np.cos(theta)
        c2w[2, 3] = radius * np.sin(theta)
        c2w[1, 3] = 0.3 * np.sin(theta * 2)
        c2w[:3, :3] = np.array([
            [-np.sin(theta), 0, -np.cos(theta)],
            [0, 1, 0],
            [np.cos(theta), 0, -np.sin(theta)]
        ])
        poses.append(c2w)
    return torch.tensor(np.array(poses), dtype=torch.float32)


def load_images_from_folder(folder, img_size=(128, 128)):
    import os
    from PIL import Image
    
    images = []
    poses = []
    
    img_files = sorted([f for f in os.listdir(folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    if len(img_files) == 0:
        raise ValueError("No images found in the folder")
    
    for i, img_file in enumerate(img_files):
        img_path = os.path.join(folder, img_file)
        img = Image.open(img_path).convert('RGB')
        img = img.resize(img_size, Image.LANCZOS)
        img = np.array(img, dtype=np.float32) / 255.0
        images.append(img)
        
        theta = (i / len(img_files)) * 2 * np.pi
        radius = 4.0
        c2w = np.eye(4, dtype=np.float32)
        c2w[0, 3] = radius * np.cos(theta)
        c2w[2, 3] = radius * np.sin(theta)
        c2w[1, 3] = 0.0
        c2w[:3, :3] = np.array([
            [-np.sin(theta), 0, -np.cos(theta)],
            [0, 1, 0],
            [np.cos(theta), 0, -np.sin(theta)]
        ], dtype=np.float32)
        poses.append(c2w)
    
    images = torch.tensor(np.array(images))
    poses = torch.tensor(np.array(poses))
    
    return images, poses
