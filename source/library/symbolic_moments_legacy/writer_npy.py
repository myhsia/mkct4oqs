import numpy as np

class MomentsWriter:
    def __init__(self, filename, flag = 'moments'):
        self.filename = filename
        self.count = 0

    def write_line(self, val):
        dim = int(val.shape[0]**0.5)
        if self.count == 0:
            np.save("moments.npy", np.array([val.reshape(dim,dim)]))
        else:
            moments = np.load("moments.npy")
            np.save("moments.npy", np.append(moments, val.reshape(dim,dim)))
        
    def close(self):
        pass
