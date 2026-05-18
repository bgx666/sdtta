from audioop import bias
import torch
import torch.nn as nn
import torch.nn.functional as F

class ImageNorm(nn.Module):
    def __init__(self, num_channels: int,norm_type: str = 'bn',num_groups: int = None):
        super().__init__()
        self.norm_type = norm_type.lower()
        if self.norm_type == 'bn':
            self.norm = nn.BatchNorm2d(num_channels)
        elif self.norm_type == 'ln':
            self.norm = nn.LayerNorm([num_channels])
        elif self.norm_type == 'gn':
            assert num_groups is not None, "num_groups must be specified for GroupNorm"
            self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels)
        else:
            raise ValueError(f"Unsupported norm_type: {norm_type}, choose 'bn', 'ln' or 'gn'.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.norm_type == 'bn':
            return self.norm(x)
        elif self.norm_type == 'ln':
            # (B, C, H, W) -> (B, H, W, C)
            x = x.permute(0, 2, 3, 1)
            x = self.norm(x)
            # (B, H, W, C) -> (B, C, H, W)
            x = x.permute(0, 3, 1, 2)
            return x
        elif self.norm_type == 'gn':
            return self.norm(x)
        else:
            raise ValueError(f"Unsupported norm_type: {self.norm_type}")

class one_part_of_networks(nn.Module):
    def __init__(self, original_part, meta_part, is_last=False):
        super().__init__()
        self.original_part = original_part
        self.meta_part = meta_part
        self.btsloss = None
        self.is_last = is_last
        self.l1_loss = nn.L1Loss(reduction='none')

    def forward(self, x, y, weight=None):
        if self.meta_part is None:
            return self.original_part(x), None

        out = self.original_part(x)
        meta_out, y_pyramid = self.meta_part(out, y, is_last=self.is_last)
        
        if self.is_last:
            self.btsloss = self.l1_loss(weight* meta_out + out.detach(), out.detach()).mean()
            out = out + weight*meta_out
        return out, y_pyramid

class build_sep_meta_block(nn.Module):
    def __init__(self, in_out_depth_s, in_out_hight_s, blocks=None,bias=False):
        super().__init__()
        self.relu = nn.ReLU()  #nn.ReLU()
        self.factor = 8
        self.in_channel = in_out_depth_s[1]
        self.out_channel = 32 #in_out_depth_s[1]//self.factor
        self.pool_kernel_size = 2
        
        self.eed = nmODE_HighOrder(self.in_channel, self.out_channel, num_block=blocks, pool_kernel_size=self.pool_kernel_size,groups=1)
        self.decoder0 = nn.Conv2d(self.out_channel, self.out_channel, kernel_size=3, padding=1, stride=1,bias=bias)
        self.decoder1 = nn.Conv2d(self.out_channel*2, self.out_channel, kernel_size=3, padding=1, stride=1,bias=bias)
        self.decoder2 = nn.Conv2d(self.out_channel*2, self.in_channel, kernel_size=1, padding=0, stride=1,bias=bias)
        self.norm1 = ImageNorm(self.out_channel, norm_type='ln')
        self.norm2 = ImageNorm(self.out_channel*2, norm_type='ln')
        self.norm3 = ImageNorm(self.out_channel*2, norm_type='ln')
        nn.init.zeros_(self.decoder2.weight)
            
    def forward(self, x, y_pyramid, is_last=False):
        b, c, h, w = x.shape
        if y_pyramid is None:
            y = torch.zeros(b, self.out_channel, h, w, device=x.device)
            y_pooled1 = torch.zeros(b, self.out_channel, h//self.pool_kernel_size, w//self.pool_kernel_size, device=x.device)
            y_pooled2 = torch.zeros(b, self.out_channel, h//self.pool_kernel_size**2, w//self.pool_kernel_size**2, device=x.device)
        else:
            y, y_pooled1, y_pooled2 = y_pyramid

        y, y_pooled1, y_pooled2 = self.eed(x, [y, y_pooled1, y_pooled2], scale=1, is_last=is_last)

        if is_last:
            y_0 = self.relu(self.decoder0(y_pooled2))
            y_up0 = F.interpolate(y_0, size=y_pooled1.shape[2:], mode='bilinear', align_corners=False)
            y_1 = self.relu(self.decoder1(torch.cat([y_pooled1, y_up0], dim=1)))
            y_up1 = F.interpolate(y_1, size=y.shape[2:], mode='bilinear', align_corners=False)
            out = self.decoder2(self.norm3(torch.cat([y, y_up1], dim=1)))
        else:
            out = None

        return out, [y, y_pooled1, y_pooled2]

class nmODE_HighOrder(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size=1, stride=1, padding=0, 
                 dilation=1, num_block=1, pool_kernel_size=2, groups=1, bias = False,
                 method='rk4', num_steps=1):
        super().__init__()
        self.pool_kernel_size = pool_kernel_size
        self.num_block = num_block
        self.method = method
        self.num_steps = num_steps

        self.g_x_list1 = nn.ModuleList()
        self.g_x_list2 = nn.ModuleList()
        self.g_x_list3 = nn.ModuleList()

        self.ln_list1 = nn.ModuleList([ImageNorm(in_channel, norm_type='ln') for _ in range(num_block)])
        self.ln_list2 = nn.ModuleList([ImageNorm(out_channel, norm_type='ln') for _ in range(num_block)])
        self.ln_list3 = nn.ModuleList([ImageNorm(out_channel, norm_type='ln') for _ in range(num_block)])

        self.dt_list = nn.ParameterList([nn.Parameter(torch.zeros(1)) for _ in range(num_block)])

        for i in range(num_block):
            self.g_x_list1.append(nn.Conv2d(in_channel, out_channel, kernel_size=1, stride=1, padding=0, dilation=dilation, groups=groups, bias=bias))
            self.g_x_list2.append(nn.Conv2d(out_channel, out_channel, kernel_size=3, stride=1, padding=1, dilation=dilation, groups=groups, bias=bias))
            self.g_x_list3.append(nn.Conv2d(out_channel, out_channel, kernel_size=3, stride=1, padding=1, dilation=dilation, groups=groups, bias=bias))

        self.lambda_ = nn.Parameter(torch.zeros(1))
        self.sigma = nn.ReLU()
        self.cur_block = 0

    def _compute_external_input(self, x):
        block_idx = self.cur_block
        dx1 = self.g_x_list1[block_idx](x)
        dx1_pooled = F.avg_pool2d(dx1, kernel_size=self.pool_kernel_size, stride=self.pool_kernel_size)
        dx2 = self.sigma(self.g_x_list2[block_idx](dx1_pooled))
        dx2_pooled = F.avg_pool2d(dx2, kernel_size=self.pool_kernel_size, stride=self.pool_kernel_size)
        dx3 = self.sigma(self.g_x_list3[block_idx](dx2_pooled))
        return dx1, dx2, dx3

    def _f(self, y, dx):
        lambda_ = torch.exp(self.lambda_)+1
        return  -lambda_*y + torch.pow(torch.sin(y + dx), 2)

    def _solve_ode_euler(self, y, dx, dt):
        return y + dt * self._f(y, dx)

    def _solve_ode_rk4(self, y, dx, dt):
        k1 = self._f(y, dx)
        k2 = self._f(y + dt/2 * k1, dx)
        k3 = self._f(y + dt/2 * k2, dx)
        k4 = self._f(y + dt * k3, dx)
        return y + dt/6 * (k1 + 2*k2 + 2*k3 + k4)

    def _solve_ode(self, y, dx, dt):
        if self.method == 'euler':
            return self._solve_ode_euler(y, dx, dt)
        elif self.method == 'rk4':
            return self._solve_ode_rk4(y, dx, dt)
        else:
            raise ValueError(f"Unknown method: {self.method}")

    def forward(self, x, y_pyramid, scale, is_last=False):
        y, y_pooled1, y_pooled2 = y_pyramid
        dt = torch.exp(self.dt_list[self.cur_block])

        dx1, dx2, dx3 = self._compute_external_input(x)
        step_dt = dt / self.num_steps
        
        y_new = y
        y_pooled1_new = y_pooled1
        y_pooled2_new = y_pooled2
        
        for _ in range(self.num_steps):
            y_new = self._solve_ode(y_new, dx1, step_dt)
            y_pooled1_new = self._solve_ode(y_pooled1_new, dx2, step_dt)
            y_pooled2_new = self._solve_ode(y_pooled2_new, dx3, step_dt)
        
        self.cur_block += 1
        if self.cur_block >= self.num_block:
            self.cur_block = 0
        
        return y_new, y_pooled1_new, y_pooled2_new



def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    temprature = 1
    x = x/ temprature
    x = -(x.softmax(1) * x.log_softmax(1)).sum(1)
    return x

def entropy_minimization(outputs, e_margin=0.4, tau=None, w_min=0.0):
    ent = softmax_entropy(outputs) 
    weights = torch.ones_like(ent)
    mask_high = ent > e_margin
    weights[mask_high] = 0.
    if w_min > 0:
        weights = torch.clamp(weights, min=w_min)
    weighted_loss = (ent * weights).mean(0)
    mean_ent = ent.mean(0)
    return weighted_loss, mean_ent


class classifier(nn.Module):
    def __init__(self, bn1=None, relu=None, fc=None, imgnet=False):
        super().__init__()
        self.bn1 = bn1
        self.relu = relu
        self.fc = fc
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.imgnet = imgnet

    def forward(self, x):
        b = x.shape[0]
        
        if self.imgnet:
            out = self.avg_pool(x)
            out = out.view(b, -1)
            out = self.fc(out)
            return out
        
        else:
            out = self.relu(self.bn1(x))
            out = F.avg_pool2d(out, 8)
            out = out.view(b, -1)
            out = self.fc(out)
            return out


class input_conv(nn.Module):
    def __init__(self, norm, conv1, bn1, relu, max_pool=None):
        super().__init__()
        self.norm = norm
        self.conv1 = conv1
        self.bn1 = bn1
        self.relu = relu
        self.max_pool = max_pool

    def forward(self, x):
        if self.norm is not None:
            x = self.norm(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        if self.max_pool is not None:
            out = self.max_pool(out)
        return out

class AuxiliaryClassifier(nn.Module):
    def __init__(self, in_channels, num_classes=None):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        #self.fc = nn.Linear(in_channels, num_classes,bias=False)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels//4,bias=False),
            nn.Linear(in_channels//4, num_classes,bias=False)
        )
    
    def forward(self, x):
        # 输入: (B, C, H, W)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)  # (B, C)
        return self.fc(x)

def get_model_structure(model, arch_name):
    module_list = []
    input_depth_list = []
    input_height_list = []
    stage_index = []
    classifier_wrapper = None
    conv1_wrapper = None

    if arch_name == 'Hendrycks2020AugMix_ResNeXt':
        conv1_wrapper = input_conv(None, model.conv_1_3x3, model.bn_1, nn.ReLU(inplace=True), None)
        module_list = [
            model.stage_1[0], model.stage_1[1], model.stage_1[2],
            model.stage_2[0], model.stage_2[1], model.stage_2[2],
            model.stage_3[0], model.stage_3[1], model.stage_3[2]
        ]
        input_depth_list = [64, 256, 256, 256, 512, 512, 512, 1024, 1024, 1024]
        input_height_list = [32, 32, 32, 32, 16, 16, 16, 8, 8, 8]
        classifier_wrapper = classifier(fc=model.classifier, imgnet=True)
        stage_index = [0, 3, 6]

    elif arch_name == 'Hendrycks2020AugMix_WRN':
        conv1_wrapper = model.conv1
        module_list = [*model.block1.layer, *model.block2.layer, *model.block3.layer]
        input_depth_list = [16] + [32]*11 + [64]*6 + [128]*1
        input_depth_list = [16, 32, 32, 32, 32, 32, 32, 64, 64, 64, 64, 64, 64, 128, 128, 128, 128, 128, 128]
        input_height_list = [32]*7 + [16]*6 + [8]*6
        classifier_wrapper = classifier(model.bn1, model.relu, model.fc)
        stage_index = [0, 6, 12]

    elif arch_name == 'Standard':
        conv1_wrapper = model.conv1
        module_list = [*model.block1.layer, *model.block2.layer, *model.block3.layer]
        input_depth_list = [16, 160, 160, 160, 160, 320, 320, 320, 320, 640, 640, 640, 640]
        input_height_list = [32, 32, 32, 32, 32, 16, 16, 16, 16, 8, 8, 8, 8]
        classifier_wrapper = classifier(model.bn1, model.relu, model.fc)
        stage_index = [0, 4, 8]

    elif arch_name == 'resnet50' or arch_name == 'Hendrycks2020AugMix':
        conv1_wrapper = input_conv(model[0], model[1].conv1, model[1].bn1, model[1].relu, model[1].maxpool)
        module_list = [*model[1].layer1, *model[1].layer2, *model[1].layer3, *model[1].layer4]
        input_depth_list = [64, 256, 256, 256, 512, 512, 512, 512, 1024, 1024, 1024, 1024, 1024, 1024, 2048, 2048, 2048]
        input_height_list = [56]*4 + [28]*4 + [14]*6 + [7]*3
        classifier_wrapper = classifier(fc=model[1].fc, imgnet=True)
        stage_index = [0, 3, 7, 13]
    
    else:
        raise ValueError(f"Unsupported architecture: {arch_name}")

    return {
        'conv1': conv1_wrapper,
        'module_list': module_list,
        'input_depth_list': input_depth_list,
        'input_height_list': input_height_list,
        'classifier': classifier_wrapper,
        'stage_index': stage_index
    }

