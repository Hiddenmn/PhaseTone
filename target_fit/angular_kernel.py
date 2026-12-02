import torch
from poreaug.fixed_native_ct_diffusion import FixedNativeCTProcess

class AngularGaussian(FixedNativeCTProcess):
    def __init__(self,timesteps=128):
        super().__init__('conditional_ddpm',timesteps)
    def corrupt(self,clean,time,noise):
        z,_=super().corrupt(clean,time,noise)
        a=self.coefficient(time);return z,a.sqrt()*noise-(1-a).sqrt()*clean
    def predict_clean(self,state,prediction,time):
        self._time(time)
        if state.shape!=prediction.shape or len(state)!=len(time):raise ValueError('Prediction, state and time must match')
        a=self.coefficient(time);return a.sqrt()*state-(1-a).sqrt()*prediction
