#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
This code belongs to the paper:
-- Tripura, T., & Chakraborty, S. (2022). Wavelet neural operator: a neural 
   operator for parametric partial differential equations. arXiv preprint arXiv:2205.02191.
   
This code is for 2-D Navier-Stokes equation (2D time-dependent problem).
"""

import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.animation import FuncAnimation
from utils import *

from timeit import default_timer
from pytorch_wavelets import DTCWTForward, DTCWTInverse
import xarray as xr

torch.manual_seed(0)
np.random.seed(0)

# %%
""" Def: 2d Wavelet layer """
class WaveConv2dCwt(nn.Module):
    def __init__(self, in_channels, out_channels, level, size, wavelet1, wavelet2):
        super(WaveConv2dCwt, self).__init__()

        """
        2D Wavelet layer. It does DWT, linear transform, and Inverse dWT. 
        !! It is computationally expensive than the discrete "WaveConv2d" !!
        """

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.level = level
        self.wavelet_level1 = wavelet1
        self.wavelet_level2 = wavelet2        
        dummy_data = torch.randn( 1,1,*size ) 
        dwt_ = DTCWTForward(J=self.level, biort=self.wavelet_level1,
                            qshift=self.wavelet_level2)
        mode_data, mode_coef = dwt_(dummy_data)
        self.modes1 = mode_data.shape[-2]
        self.modes2 = mode_data.shape[-1]
        self.modes21 = mode_coef[-1].shape[-3]
        self.modes22 = mode_coef[-1].shape[-2]
        
        # Parameter initilization
        self.scale = (1 / (in_channels * out_channels))
        self.weights0 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2))
        self.weights15r = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes21, self.modes22))
        self.weights15c = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes21, self.modes22))
        self.weights45r = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes21, self.modes22))
        self.weights45c = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes21, self.modes22))
        self.weights75r = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes21, self.modes22))
        self.weights75c = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes21, self.modes22))
        self.weights105r = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes21, self.modes22))
        self.weights105c = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes21, self.modes22))
        self.weights135r = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes21, self.modes22))
        self.weights135c = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes21, self.modes22))
        self.weights165r = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes21, self.modes22))
        self.weights165c = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes21, self.modes22))

    # Convolution
    def mul2d(self, input, weights):
        # (batch, in_channel, x,y ), (in_channel, out_channel, x,y) -> (batch, out_channel, x,y)
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x):
        """
        Input parameters: 
        -----------------
        x : tensor, shape-[Batch * Channel * x * y]
        Output parameters: 
        ------------------
        x : tensor, shape-[Batch * Channel * x * y]
        """        
        # Compute dual tree continuous Wavelet coefficients 
        cwt = DTCWTForward(J=self.level, biort=self.wavelet_level1, qshift=self.wavelet_level2).to(x.device)
        x_ft, x_coeff = cwt(x)
        
        out_ft = torch.zeros_like(x_ft, device= x.device)
        out_coeff = [torch.zeros_like(coeffs, device= x.device) for coeffs in x_coeff]
        
        # Multiply the final approximate Wavelet modes
        out_ft = self.mul2d(x_ft[:, :, :self.modes1, :self.modes2], self.weights0)
        # Multiply the final detailed wavelet coefficients        
        out_coeff[-1][:,:,0,:,:,0] = self.mul2d(x_coeff[-1][:,:,0,:,:,0].clone(), self.weights15r)
        out_coeff[-1][:,:,0,:,:,1] = self.mul2d(x_coeff[-1][:,:,0,:,:,1].clone(), self.weights15c)
        out_coeff[-1][:,:,1,:,:,0] = self.mul2d(x_coeff[-1][:,:,1,:,:,0].clone(), self.weights45r)
        out_coeff[-1][:,:,1,:,:,1] = self.mul2d(x_coeff[-1][:,:,1,:,:,1].clone(), self.weights45c)
        out_coeff[-1][:,:,2,:,:,0] = self.mul2d(x_coeff[-1][:,:,2,:,:,0].clone(), self.weights75r)
        out_coeff[-1][:,:,2,:,:,1] = self.mul2d(x_coeff[-1][:,:,2,:,:,1].clone(), self.weights75c)
        out_coeff[-1][:,:,3,:,:,0] = self.mul2d(x_coeff[-1][:,:,3,:,:,0].clone(), self.weights105r)
        out_coeff[-1][:,:,3,:,:,1] = self.mul2d(x_coeff[-1][:,:,3,:,:,1].clone(), self.weights105c)
        out_coeff[-1][:,:,4,:,:,0] = self.mul2d(x_coeff[-1][:,:,4,:,:,0].clone(), self.weights135r)
        out_coeff[-1][:,:,4,:,:,1] = self.mul2d(x_coeff[-1][:,:,4,:,:,1].clone(), self.weights135c)
        out_coeff[-1][:,:,5,:,:,0] = self.mul2d(x_coeff[-1][:,:,5,:,:,0].clone(), self.weights165r)
        out_coeff[-1][:,:,5,:,:,1] = self.mul2d(x_coeff[-1][:,:,5,:,:,1].clone(), self.weights165c)
        
        # Return to physical space        
        icwt = DTCWTInverse(biort=self.wavelet_level1, qshift=self.wavelet_level2).to(x.device)
        x = icwt((out_ft, out_coeff))
        return x

# %%
""" The forward operation """
class WNO2d(nn.Module):
    def __init__(self, width, level, layers, size, wavelet, in_channel, grid_range, split):
        super(WNO2d, self).__init__()

        """
        The WNO network. It contains l-layers of the Wavelet integral layer.
        1. Lift the input using v(x) = self.fc0 .
        2. l-layers of the integral operators v(+1) = g(K(.) + W)(v).
            W is defined by self.w; K is defined by self.conv.
        3. Project the output of last layer using self.fc1 and self.fc2.
        
        input: the solution of the coefficient function and locations (a(x, y), x, y)
        input shape: (batchsize, x=s, y=s, c>=3)
        output: the solution 
        output shape: (batchsize, x=s, y=s, c>=1)
        """

        self.level = level
        self.width = width
        self.layers = layers
        self.size = size
        self.wavelet1 = wavelet[0]
        self.wavelet2 = wavelet[1]
        self.in_channel = in_channel
        self.grid_range = grid_range 
        self.split = split
        self.tokenizer = tokenizer(split, split)
        self.padding = 0
        
        self.fc0 = nn.Linear(self.in_channel, self.width) # input channel is 3: (a(x, y), x, y)
        self.conv_0 = nn.ModuleList()
        self.w_0 = nn.ModuleList()
        for i in range( self.layers ):
            self.conv_0.append( WaveConv2dCwt(self.width*split**2, self.width*split**2, self.level, self.size,
                                            self.wavelet1, self.wavelet2) )
            self.w_0.append( nn.Conv2d(self.width*split**2, self.width*split**2, 1) )
        
        # self.conv_0 = nn.ModuleList()
        # self.w_0 = nn.ModuleList()
        # for i in range( self.layers ):
        #     self.conv_0.append( WaveConv2dCwt(self.width, self.width, self.level, self.size,
        #                                     self.wavelet1, self.wavelet2) )
        #     self.w_0.append( nn.Conv2d(self.width, self.width, 1) )
            
        # self.conv_1 = nn.ModuleList()
        # self.w_1 = nn.ModuleList()
        # for i in range( self.layers ):
        #     self.conv_1.append( WaveConv2dCwt(self.width, self.width, self.level, self.size,
        #                                     self.wavelet1, self.wavelet2) )
        #     self.w_1.append( nn.Conv2d(self.width, self.width, 1) )
            
        # self.conv_2 = nn.ModuleList()
        # self.w_2 = nn.ModuleList()
        # for i in range( self.layers ):
        #     self.conv_2.append( WaveConv2dCwt(self.width, self.width, self.level, self.size,
        #                                     self.wavelet1, self.wavelet2) )
        #     self.w_2.append( nn.Conv2d(self.width, self.width, 1) )
            
        # self.conv_3 = nn.ModuleList()
        # self.w_3 = nn.ModuleList()
        # for i in range( self.layers ):
        #     self.conv_3.append( WaveConv2dCwt(self.width, self.width, self.level, self.size,
        #                                     self.wavelet1, self.wavelet2) )
        #     self.w_3.append( nn.Conv2d(self.width, self.width, 1) )
            
        # self.conv_4 = nn.ModuleList()
        # self.w_4 = nn.ModuleList()
        # for i in range( self.layers ):
        #     self.conv_4.append( WaveConv2dCwt(self.width, self.width, self.level, self.size,
        #                                     self.wavelet1, self.wavelet2) )
        #     self.w_4.append( nn.Conv2d(self.width, self.width, 1) )
            
        # self.conv_5 = nn.ModuleList()
        # self.w_5 = nn.ModuleList()
        # for i in range( self.layers ):
        #     self.conv_5.append( WaveConv2dCwt(self.width, self.width, self.level, self.size,
        #                                     self.wavelet1, self.wavelet2) )
        #     self.w_5.append( nn.Conv2d(self.width, self.width, 1) )
            
        # self.conv_6 = nn.ModuleList()
        # self.w_6 = nn.ModuleList()
        # for i in range( self.layers ):
        #     self.conv_6.append( WaveConv2dCwt(self.width, self.width, self.level, self.size,
        #                                     self.wavelet1, self.wavelet2) )
        #     self.w_6.append( nn.Conv2d(self.width, self.width, 1) )
            
        # self.conv_7 = nn.ModuleList()
        # self.w_7 = nn.ModuleList()
        # for i in range( self.layers ):
        #     self.conv_7.append( WaveConv2dCwt(self.width, self.width, self.level, self.size,
        #                                     self.wavelet1, self.wavelet2) )
        #     self.w_7.append( nn.Conv2d(self.width, self.width, 1) )
            
        # self.conv_8 = nn.ModuleList()
        # self.w_8 = nn.ModuleList()
        # for i in range( self.layers ):
        #     self.conv_8.append( WaveConv2dCwt(self.width, self.width, self.level, self.size,
        #                                     self.wavelet1, self.wavelet2) )
        #     self.w_8.append( nn.Conv2d(self.width, self.width, 1) )
            
        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        grid = self.get_grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=-1)    
        x = self.fc0(x)                      # Shape: Batch * x * y * Channel
        # print(x.shape)
        x = self.tokenizer.split(x)
        # print(x.shape)
        x = x.permute(0, 3, 1, 2, 4)            # Shape: Batch * Channel * x * y
        # print(x.shape)
        x_out = torch.cat(( torch.tensor_split(x, self.split**2, dim=4) ), dim=1).squeeze(-1)
        # print(x_out.shape)
        
        if self.padding != 0:
            x_out = F.pad(x_out, [0,self.padding, 0,self.padding]) 
        
        for index, (convl, wl) in enumerate( zip(self.conv_0, self.w_0) ):
            x_out = convl(x_out) + wl(x_out) 
            if index != self.layers - 1:     # Final layer has no activation    
                x_out = F.gelu(x_out)                # Shape: Batch * Channel * x * y
        
        # x_out = torch.zeros_like(x, device=device)
        
        # x0 = x[..., 0]
        # for index, (convl, wl) in enumerate( zip(self.conv_0, self.w_0) ):
        #     x0 = convl(x0) + wl(x0) 
        #     if index != self.layers - 1:     # Final layer has no activation    
        #         x0 = F.gelu(x0)                # Shape: Batch * Channel * x * y
        # x_out[..., 0] = x0 
        
        # x0 = x[..., 1]
        # for index, (convl, wl) in enumerate( zip(self.conv_1, self.w_1) ):
        #     x0 = convl(x0) + wl(x0) 
        #     if index != self.layers - 1:     # Final layer has no activation    
        #         x0 = F.gelu(x0)                # Shape: Batch * Channel * x * y
        # x_out[..., 1] = x0
        
        # x0 = x[..., 2]
        # for index, (convl, wl) in enumerate( zip(self.conv_2, self.w_2) ):
        #     x0 = convl(x0) + wl(x0) 
        #     if index != self.layers - 1:     # Final layer has no activation    
        #         x0 = F.gelu(x0)                # Shape: Batch * Channel * x * y
        # x_out[..., 2] = x0
        
        # x0 = x[..., 3]
        # for index, (convl, wl) in enumerate( zip(self.conv_3, self.w_3) ):
        #     x0 = convl(x0) + wl(x0) 
        #     if index != self.layers - 1:     # Final layer has no activation    
        #         x0 = F.gelu(x0)                # Shape: Batch * Channel * x * y
        # x_out[..., 3] = x0
        
        # x0 = x[..., 4]
        # for index, (convl, wl) in enumerate( zip(self.conv_4, self.w_4) ):
        #     x0 = convl(x0) + wl(x0) 
        #     if index != self.layers - 1:     # Final layer has no activation    
        #         x0 = F.gelu(x0)                # Shape: Batch * Channel * x * y
        # x_out[..., 4] = x0
        
        # x0 = x[..., 5]
        # for index, (convl, wl) in enumerate( zip(self.conv_5, self.w_5) ):
        #     x0 = convl(x0) + wl(x0) 
        #     if index != self.layers - 1:     # Final layer has no activation    
        #         x0 = F.gelu(x0)                # Shape: Batch * Channel * x * y
        # x_out[..., 5] = x0
        
        # x0 = x[..., 6]
        # for index, (convl, wl) in enumerate( zip(self.conv_6, self.w_6) ):
        #     x0 = convl(x0) + wl(x0) 
        #     if index != self.layers - 1:     # Final layer has no activation    
        #         x0 = F.gelu(x0)                # Shape: Batch * Channel * x * y
        # x_out[..., 6] = x0
        
        # x0 = x[..., 7]
        # for index, (convl, wl) in enumerate( zip(self.conv_7, self.w_7) ):
        #     x0 = convl(x0) + wl(x0) 
        #     if index != self.layers - 1:     # Final layer has no activation    
        #         x0 = F.gelu(x0)                # Shape: Batch * Channel * x * y
        # x_out[..., 7] = x0
        
        # x0 = x[..., 8]
        # for index, (convl, wl) in enumerate( zip(self.conv_8, self.w_8) ):
        #     x0 = convl(x0) + wl(x0) 
        #     if index != self.layers - 1:     # Final layer has no activation    
        #         x0 = F.gelu(x0)                # Shape: Batch * Channel * x * y
        # x_out[..., 8] = x0
        
        x_out = torch.stack(( torch.tensor_split(x_out, self.split**2, dim=1) ), dim=-1)
        # print(x_out.shape)
        # gg
        if self.padding != 0:
            x_out = x_out[..., :-self.padding, :-self.padding]     
        
        x_out = x_out.permute(0, 2, 3, 1, 4)            # Shape: Batch * x * y * Channel
        x_out = self.tokenizer.reconstruct(x_out)
        x_out = F.gelu( self.fc1(x_out) )            # Shape: Batch * x * y * Channel
        x_out = self.fc2(x_out)                      # Shape: Batch * x * y * Channel
        return x_out
    
    def get_grid(self, shape, device):
        # The grid of the solution
        batchsize, size_x, size_y = shape[0], shape[1], shape[2]
        gridx = torch.tensor(np.linspace(self.grid_range[0][0], self.grid_range[0][1], size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1, 1).repeat([batchsize, 1, size_y, 1])
        gridy = torch.tensor(np.linspace(self.grid_range[1][0], self.grid_range[1][1], size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, size_y, 1).repeat([batchsize, size_x, 1, 1])
        return torch.cat((gridx, gridy), dim=-1).to(device)            

# %%
""" Model configurations """
PATH_u10 = 'data/wind_u10_hourly_2019_2020.grib'
PATH_v10 = 'data/wind_v10_hourly_2019_2020.grib'
year_2019 = 8760
jan_to_apr = 2976
may = 742

ntrain = jan_to_apr//12
ntest = may//12

batch_size = 6
learning_rate = 0.001

epochs = 500
step_size = 50   # weight-decay step size
gamma = 0.5      # weight-decay rate

wavelet = ['near_sym_b', 'qshift_b']  # wavelet basis function
level = 5        # lavel of wavelet decomposition
width = 30       # uplifting dimension
layers = 4       # no of wavelet layers

split = 2        # token-size-factor  
sub = 3          # subsampling rate
height_image = int((720)/sub)
width_image = int((1440)/sub)

h, w = height_image//split, width_image//split           # total grid size divided by the subsampling rate
grid_range = ([0, 360], [-90, 90])
in_channel = 14  # input channel is 12: (10 for a(x,t1-t10), 2 for x)

T_in = 0
T = 12           # No of prediction steps
step = 1         # Look-ahead step size

# %%
""" Read data """
ds_u10 = xr.open_dataset(PATH_u10, engine='cfgrib')
ds_v10 = xr.open_dataset(PATH_v10, engine='cfgrib')

u10 = np.array(ds_u10["u10"][year_2019:year_2019+jan_to_apr+may, :720:sub, ::sub])
v10 = np.array(ds_v10["v10"][year_2019:year_2019+jan_to_apr+may, :720:sub, ::sub])
data = torch.tensor( np.sqrt( u10**2 + v10**2 ) )
# del u10, v10

hour_size = data.shape[0]
Tn = T*int(hour_size/T)
x_data = data[:-1, :, :][:Tn, ...].permute(1,2,0)
y_data = data[1:, :, :][:Tn, ...].permute(1,2,0)

x_data = x_data.reshape(height_image, width_image, Tn, 1)
x_data = list(torch.split(x_data, T, dim=2))
x_data = torch.cat((x_data), dim=-1).permute(3,0,1,2)

y_data = y_data.reshape(height_image, width_image, Tn, 1)
y_data = list(torch.split(y_data, T, dim=2))
y_data = torch.cat((y_data), dim=-1).permute(3,0,1,2)

# %%
# tt = tokenizer(2,2)
# dd = tt.split(x_data)
# dd1 = torch.cat(( torch.tensor_split(dd, 4, dim=4) ), dim=3).squeeze(-1)
# dd2 = torch.stack(( torch.tensor_split(dd1, 4, dim=3) ), dim=-1)

# %%
x_train = x_data[:ntrain, :, :]
y_train = y_data[:ntrain, :, :]

x_test = x_data[-ntest:, :, :]
y_test = y_data[-ntest:, :, :]
# del x_data, y_data

train_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train, y_train),
                                           batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_test, y_test),
                                          batch_size=batch_size, shuffle=False)

# %%
""" The model definition """
model = WNO2d(width=width, level=level, layers=layers, size=[h,w], wavelet=wavelet,
              in_channel=in_channel, grid_range=grid_range, split=split).to(device)
print(count_params(model))

# %%
""" Training and testing """
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

train_loss = torch.zeros(epochs)
test_loss = torch.zeros(epochs)
myloss = LpLoss(size_average=False)
for ep in range(epochs):
    model.train()
    t1 = default_timer()
    train_l2_step = 0
    train_l2_batch = 0
    for xx, yy in train_loader:
        loss = 0
        xx = xx.to(device)
        yy = yy.to(device)
        
        for t in range(0, T, step):
            y = yy[..., t:t + step] # t:t+step, retains the third dimension,

            im = model(xx)            
            loss += myloss(im.reshape(im.shape[0], -1), y.reshape(im.shape[0], -1))
            
            if t == 0:
                pred = im
            else:
                pred = torch.cat((pred, im), -1)
            xx = torch.cat((xx[..., step:], im), dim=-1)

        train_l2_step += loss.item()
        train_l2_batch += myloss(pred.reshape(pred.shape[0], -1), yy.reshape(pred.shape[0], -1)).item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    test_l2_step = 0
    test_l2_batch = 0
    with torch.no_grad():
        for xx, yy in test_loader:
            loss = 0
            xx = xx.to(device)
            yy = yy.to(device)

            for t in range(0, T, step):
                y = yy[..., t:t + step]
                im = model(xx)
                loss += myloss(im.reshape(im.shape[0], -1), y.reshape(im.shape[0], -1))

                if t == 0:
                    pred = im
                else:
                    pred = torch.cat((pred, im), -1)
                xx = torch.cat((xx[..., step:], im), dim=-1)

            test_l2_step += loss.item()
            test_l2_batch += myloss(pred.reshape(pred.shape[0], -1), yy.reshape(pred.shape[0], -1)).item()

    train_loss[ep] = train_l2_step/ntrain/(T/step)
    test_loss[ep] = test_l2_step/ntest/(T/step)
    
    t2 = default_timer()
    scheduler.step()
    print('Epoch-{}, Time-{:0.4f}, Train-L2-Step-{:0.4f}, Train-L2-Batch-{:0.4f}, Test-L2-Step-{:0.4f}, Test-L2-Batch-{:0.4f}'
          .format(ep, t2-t1, train_l2_step/ntrain/(T/step), train_l2_batch/ntrain, test_l2_step/ntest/(T/step),
          test_l2_batch/ntest))
    
    if ep % 50 == 0:
        torch.save(model, 'model/WNO_weather_2')

# %%
""" Prediction """
prediction = []
test_e = []     
with torch.no_grad():
    
    index = 0
    for xx, yy in test_loader:
        test_l2_step = 0
        test_l2_batch = 0
        loss = 0
        xx = xx.to(device)
        yy = yy.to(device)

        for t in range(0, T, step):
            y = yy[..., t:t + step]
            im = model(xx)
            loss += myloss(im.reshape(im.shape[0], -1), y.reshape(im.shape[0], -1))

            if t == 0:
                pred = im
            else:
                pred = torch.cat((pred, im), -1)
            xx = torch.cat((xx[..., step:], im), dim=-1)
            
        prediction.append( pred.cpu() )
        test_l2_step += loss.item()
        test_l2_batch += myloss(pred.reshape(1, -1), yy.reshape(1, -1)).item()
        test_e.append( test_l2_step )
        index += 1
        
        print("Batch-{}, Test-loss-step-{:0.6f}, Test-loss-batch-{:0.6f}".format(
            index, test_l2_step/batch_size/(T/step), test_l2_batch) )
        
prediction = torch.cat((prediction))
test_e = torch.tensor((test_e))         
print('Mean Testing Error:', 100*torch.mean(test_e).numpy()/batch_size/(T/step), '%')

# %%
# """ Plotting """  
# plt.rcParams["font.family"] = "serif"
# plt.rcParams['font.size'] = 14

# figure1, ax = plt.subplots(nrows=4, ncols=4, figsize = (20, 10))
# plt.subplots_adjust(hspace=0.15)
# sample = 35
# index = 0
# for value in range(T):
#     if value % 3 == 0:
#         if index == 0:
#             ax[0, index].imshow(x_test[sample,:,:,0], cmap='jet', extent=[0,360,90,-90], interpolation='Gaussian')
#             ax[0, index].set_title('t={}s'.format(value+10), color='b', fontsize=18, fontweight='bold')
#             ax[0, index].set_ylabel('IC', rotation=90, color='r', fontsize=20)
            
#             ax[1, index].imshow(y_test[sample,:,:,value], cmap='jet', extent=[0,360,90,-90], interpolation='Gaussian')
#             ax[1, index].set_ylabel('Prediction', rotation=90, color='b', fontsize=20)
            
#             ax[2, index].imshow(prediction[sample,:,:,value], cmap='jet', extent=[0,360,90,-90], interpolation='Gaussian')
#             ax[2, index].set_ylabel('Truth', rotation=90, color='g', fontsize=20)
            
#             ax[3, index].imshow(np.abs(y_test[sample,:,:,value]-prediction[sample,:,:,value]),
#                                      vmin=0, vmax=0.5, cmap='jet', extent=[0,360,90,-90], interpolation='Gaussian')
#             ax[3, index].set_ylabel('Error', rotation=90, color='purple', fontsize=20)
#         else:
#             ax[0, index].imshow(x_test.numpy()[sample,:,:,0], cmap='jet', extent=[0,360,90,-90], interpolation='Gaussian')
#             ax[0, index].set_title('t={}s'.format(value+10), color='b', fontsize=18, fontweight='bold')
            
#             ax[1, index].imshow(y_test[sample,:,:,value], cmap='jet', extent=[0,360,90,-90], interpolation='Gaussian')
            
#             ax[2, index].imshow(prediction[sample,:,:,value], cmap='jet', extent=[0,360,90,-90], interpolation='Gaussian')
            
#             if index == 7:
#                 im = ax[3, index].imshow(np.abs(y_test[sample,:,:,value]-prediction[sample,:,:,value]),
#                                          vmin=0, vmax=0.5, cmap='jet', extent=[0,360,90,-90], interpolation='Gaussian')
#                 plt.colorbar(im, ax=ax[3, index], fraction=0.045)
#             else:
#                 ax[3, index].imshow(np.abs(y_test[sample,:,:,value]-prediction[sample,:,:,value]),
#                                          vmin=0, vmax=0.5, cmap='jet', extent=[0,360,90,-90], interpolation='Gaussian')
#         index = index + 1

# %%
"""
For saving the trained model and prediction data
"""
# torch.save(model, 'model/WNO_weather_2')
scipy.io.savemat('results/wno_results_weather_2.mat', mdict={'x_test':x_test.cpu().numpy(),
                                                    'y_test':y_test.cpu().numpy(),
                                                    'prediction':prediction.cpu().numpy(),  
                                                    'test_e':test_e.cpu().numpy()})

# %%
# STOP 
# """
# Animation
# """
# x_prediction = x_test.permute(1,2,3,0)
# x_prediction = torch.tensor_split( x_prediction, 61, dim=3)
# x_prediction = torch.cat(( x_prediction ), dim=2)
# x_prediction = x_prediction.squeeze(-1).permute(2,0,1)

# y_prediction = y_test.permute(1,2,3,0)
# y_prediction = torch.tensor_split( y_prediction, 61, dim=3)
# y_prediction = torch.cat(( y_prediction ), dim=2)
# y_prediction = y_prediction.squeeze(-1).permute(2,0,1)

# wno_prediction = prediction.permute(1,2,3,0)
# wno_prediction = torch.tensor_split( wno_prediction, 61, dim=3)
# wno_prediction = torch.cat(( wno_prediction ), dim=2)
# wno_prediction = wno_prediction.squeeze(-1).permute(2,0,1)

# # %%
# """ Plotting """ 
# plt.rcParams["font.family"] = "serif"
# plt.rcParams['font.size'] = 16

# length = wno_prediction.shape[0]

# fig9, ax = plt.subplots(nrows=1, ncols=2, figsize=(10,6), dpi=100)

# def update(x, y, k):
#     print(k)    
#     ax[0].cla()
#     # ax[0].imshow(x, origin='upper', cmap='nipy_spectral', interpolation='spline36') 
#     ax[0].imshow(x, origin='upper', cmap='jet', extent=[0,360,90,-90]) 
#     ax[0].set_xlabel('Longitude ($^{\circ}$)', fontweight='bold'); 
#     ax[0].set_ylabel('Latitude ($^{\circ}$)', fontweight='bold')
#     ax[0].set_title('(a) Truth, May, Hour-{}'.format(k+1), y=1.05, fontweight='bold')
    
#     ax[1].cla()
#     # ax[1].imshow(y, origin='upper', cmap='nipy_spectral', interpolation='spline36') 
#     ax[1].imshow(y, origin='upper', cmap='jet', extent=[0,360,90,-90]) 
#     ax[1].set_xlabel('Longitude ($^{\circ}$)', fontweight='bold'); 
#     ax[1].set_ylabel('Latitude ($^{\circ}$)', fontweight='bold')
#     ax[1].set_title('(b) WNO, May, Hour-{}'.format(k+1), y=1.05, fontweight='bold')
#     plt.suptitle('Wind velocity prediction using WNO', fontweight='bold', fontsize=24)

# def animate(k):
#     update(y_prediction[k,:,:], wno_prediction[k,:,:], k)
    
# anim = animation.FuncAnimation(fig=fig9, func=animate, interval=1, 
#                                      frames=length, repeat=False)
# anim.save("Animation_hourly_wind.gif", fps=30)

