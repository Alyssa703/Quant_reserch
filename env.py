import numpy as np
class Pricingenv:
    def __init__(self,init_price,cost,a,b,noise_std=0.2,max_step=100,alpha=0.2,gamma_loss=0.5,gamma_gain=0.1):
        self.init_price=init_price
        self.price=init_price
        self.cost=cost
        self.a=a
        self.b=b
        self.noise_std=noise_std
        self.max_step=max_step
        self.current_step=0
        self.last_demand=0
        self.alpha=alpha
        self.gamma_loss=gamma_loss
        self.gamma_gain=gamma_gain
    def _get_state(self):
        return np.array([self.price,self.last_demand,self.ref_price],dtype=np.float32)
    def reset(self):
        self.price=self.init_price
        self.current_step=0
        self.last_demand=0
        self.ref_price=self.init_price
        return self._get_state()
    def step(self,action):
        """
        action=0,no move
        action=-1,decrease
        action=1,increase
        """
        if action==-1:
            self.price-=1
        elif action==1:
            self.price+=1
        self.price=max(0.01,self.price)
        base_demand=self.a * np.exp(-self.b*self.price)
        price_diff=self.price-self.ref_price
        if price_diff>0:
            ref_effect=np.exp(-self.gamma_loss*price_diff)
        else:            
            ref_effect=np.exp(self.gamma_gain*price_diff)
        noise=np.random.lognormal(mean=0,sigma=self.noise_std)
        demand=int(max(0,base_demand*ref_effect*noise))
        profit=(self.price-self.cost)*demand
        self.ref_price=self.alpha*self.price+(1-self.alpha)*self.ref_price
        self.last_demand=demand
        self.current_step+=1
        done=self.current_step>=self.max_step
        return self._get_state(),profit,done,{}
    
        
           