"""Exact kNN with query/bank tiling and adaptive CUDA OOM recovery."""
import numpy as np
import torch


def l2_normalize(x):
    x = np.asarray(x,dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


class TorchKNNIndex:
    def __init__(self, bank, device='cuda:0', query_chunk=2048, bank_chunk=None):
        if query_chunk < 1 or (bank_chunk is not None and bank_chunk < 1):
            raise ValueError('Chunk sizes must be positive')
        self.device = torch.device(device)
        self.host_bank = torch.from_numpy(np.ascontiguousarray(bank,dtype=np.float32))
        if self.host_bank.ndim != 2 or not self.host_bank.shape[0]:
            raise ValueError('Memory bank must have shape (M,D), M > 0')
        self.query_chunk = query_chunk
        self.bank_chunk = bank_chunk or len(bank)
        self.oom_retries = 0
        self.bank = None
        try: self.bank = self.host_bank.to(self.device)
        except torch.OutOfMemoryError:
            if self.device.type != 'cuda': raise
            torch.cuda.empty_cache()
            self.bank_chunk = min(self.bank_chunk,8192)
            self.oom_retries += 1

    @property
    def bank_bytes(self):
        return self.host_bank.numel()*self.host_bank.element_size()

    @property
    def resident_gpu_bytes(self):
        return self.bank_bytes if self.bank is not None and self.bank.device.type == 'cuda' else 0

    def _similarity(self, query, bank):
        return query @ bank.T

    def _block(self, q, k, bank_chunk, query_offset=0, score_filter=None):
        values = indices = None
        for begin in range(0,len(self.host_bank),bank_chunk):
            bank = (self.bank[begin:begin+bank_chunk] if self.bank is not None
                    else self.host_bank[begin:begin+bank_chunk].to(self.device))
            sims = self._similarity(q,bank)
            if score_filter is not None:score_filter(sims,query_offset,begin)
            local_v,local_i = sims.topk(min(k,len(bank)),dim=1)
            del sims,bank
            local_i += begin
            if values is None: values,indices = local_v,local_i
            else:
                candidate_v = torch.cat([values,local_v],dim=1)
                candidate_i = torch.cat([indices,local_i],dim=1)
                values,which = candidate_v.topk(min(k,candidate_v.shape[1]),dim=1)
                indices = candidate_i.gather(1,which)
        return values,indices

    @torch.inference_mode()
    def search(self, query, k=1, score_filter=None):
        query = np.asarray(query,dtype=np.float32)
        if query.ndim != 2 or query.shape[1] != self.host_bank.shape[1] or k < 1:
            raise ValueError('Query dimensions/k do not match the bank')
        k = min(k,len(self.host_bank))
        if not len(query): return np.empty((0,k),np.float32),np.empty((0,k),np.int64)
        qc = min(self.query_chunk,len(query)); bc = min(self.bank_chunk,len(self.host_bank))
        retries_before=self.oom_retries
        if self.device.type == 'cuda':
            available,_ = torch.cuda.mem_get_info(self.device)
            budget = max(1, int(.2*available))
            # Bound the score matrix and temporary top-k buffers before allocation.
            if qc*bc*4 > budget: bc = max(1,min(bc,budget//(4*qc)))
        all_v,all_i = [],[]
        offset = 0
        while offset < len(query):
            try:
                q = torch.from_numpy(np.ascontiguousarray(query[offset:offset+qc])).to(self.device)
                v,i = self._block(q,k,bc,offset,score_filter)
                all_v.append((2.*(1.-v)).cpu().numpy())
                all_i.append(i.cpu().numpy())
                offset += len(q)
                del q,v,i
            except torch.OutOfMemoryError:
                if self.device.type != 'cuda': raise
                if 'q' in locals(): del q
                torch.cuda.empty_cache()
                self.oom_retries += 1
                if qc > 1: qc = max(1,qc//2)
                elif bc > 1: bc = max(1,bc//2)
                elif self.bank is not None:
                    self.bank = None; torch.cuda.empty_cache()
                else: raise RuntimeError('CUDA cannot hold even one query/bank vector')
        # A short query must not change the tiling of a later query. Persist
        # limits only when actual hardware constraints required smaller blocks.
        if self.oom_retries>retries_before:self.query_chunk=min(self.query_chunk,qc)
        self.bank_chunk=min(self.bank_chunk,bc)
        return np.concatenate(all_v),np.concatenate(all_i)

    def close(self):
        self.bank = None
