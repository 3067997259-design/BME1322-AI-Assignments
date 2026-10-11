"""同一 actor 中真实对手与搜索模拟复用的有界 B1 动作缓存。"""
from collections import OrderedDict
import numpy as np
from .tactics import SearchDeadline


class B1Policy:
    def __init__(self, ai_class, time_limit_s=.1, capacity=8192):
        self.ai_class=ai_class;self.time_limit_s=time_limit_s;self.capacity=capacity
        self.cache=OrderedDict();self.calls=0;self.hits=0

    def __call__(self,board,player,n,k,last_move=None,remaining=None):
        key=(n,k,player,last_move,np.asarray(board,dtype=np.int8).tobytes())
        if key in self.cache:
            self.cache.move_to_end(key);self.hits+=1;return self.cache[key]
        # Do not populate the frozen policy with a shortened-budget result.
        if remaining is not None and remaining<self.time_limit_s:
            raise SearchDeadline('not enough budget for a full B1 reply')
        ai=self.ai_class(player,n,k)
        move=ai.get_move(np.asarray(board).tolist(),last_move,self.time_limit_s)
        if (not isinstance(move,(tuple,list)) or len(move)!=2
                or any(not isinstance(x,(int,np.integer)) or isinstance(x,(bool,np.bool_)) for x in move)):
            raise ValueError(f'B1 illegal move {move!r}')
        r,c=map(int,move)
        if not (0<=r<n and 0<=c<n and board[r,c]==0):raise ValueError(f'B1 illegal move {move!r}')
        self.calls+=1;self.cache[key]=(r,c)
        while len(self.cache)>self.capacity:self.cache.popitem(last=False)
        return r,c
