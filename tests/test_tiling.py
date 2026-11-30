import numpy as np
import pytest
import torch

from infra.publication_model import publication_windows, publication_owners, publication_bank, blend_alphas
from infra.native_raw import topology_windows, topology_bank
from infra.native_gpu import stitch_maps
from infra.tiling import project_mask

SHAPES=[(896,w) for w in (896,966,980,1008,1064,1092,1162,1344,1456)]


@pytest.mark.parametrize('shape',SHAPES+[(w,h) for h,w in SHAPES[1:]])
@pytest.mark.parametrize('topology',[4,5,9])
def test_rectangular_cover_unique_center_bank_and_projection(shape,topology):
    coords=publication_windows(shape,topology)
    owner=publication_owners(shape,topology)
    covered=np.zeros(shape,bool)
    features=[]
    for i,(y,x,b,r) in enumerate(coords):
        assert 0<=y<b<=shape[0] and 0<=x<r<=shape[1]
        assert y%14==x%14==0 and b-y==r-x==448
        covered[y:b,x:r]=True
        features.append(np.full((1024,1),i,np.float32))
    assert covered.all() and len(set(coords))==len(coords)
    bank=publication_bank(features,shape,topology)
    assert len(bank)==(shape[0]//14)*(shape[1]//14)
    np.testing.assert_array_equal(bank[:,0].reshape(owner.shape),owner)
    mask=np.zeros((32,40),bool);mask[5:25,8:32]=True
    projected=project_mask(mask,mask.shape,owner.shape)
    for y,x,b,r in coords:
        local=projected[y//14:b//14,x//14:r//14]
        assert local.shape==(32,32)
    for y,x in [(0,0),(owner.shape[0]//2,owner.shape[1]//2),(owner.shape[0]-1,owner.shape[1]-1)]:
        eligible=[((y+.5-(a+b)/28)**2+(x+.5-(c+d)/28)**2,i)
                  for i,(a,c,b,d) in enumerate(coords) if a//14<=y<b//14 and c//14<=x<d//14]
        assert owner[y,x]==min(eligible)[1]


@pytest.mark.parametrize('topology',[4,5,9])
def test_square_layout_and_bank_preserved(topology):
    coords=publication_windows((896,896),topology)
    assert coords==topology_windows((896,896),topology)
    features=np.random.default_rng(21).normal(size=(topology,1024,4)).astype(np.float32)
    np.testing.assert_array_equal(publication_bank(features,(896,896),topology),
                                  topology_bank(features,(896,896),topology))


@pytest.mark.parametrize('shape,expected5,expected9',[
    ((896,980),8,12),((896,1344),8,15),((896,1456),11,18)])
def test_confirmed_window_counts(shape,expected5,expected9):
    assert len(publication_windows(shape,5))==expected5
    assert len(publication_windows(shape,9))==expected9


@pytest.mark.parametrize('topology',[5,9])
def test_two_alphas_share_stitch_and_preserve_results(topology):
    device='cuda:0' if torch.cuda.is_available() else 'cpu'
    coords=publication_windows((896,980),topology)
    rng=np.random.default_rng(4)
    glob=torch.tensor(rng.random((450,491),dtype=np.float32),device=device)
    tiles=torch.tensor(rng.random((len(coords),448,448),dtype=np.float32),device=device)
    result=blend_alphas(glob,tiles,coords,(896,980),glob.shape,(.5,.65))
    for a in (.5,.65):
        original=stitch_maps(tiles,coords,(896,980),glob.shape,glob,a)
        torch.testing.assert_close(result[a],original,rtol=0,atol=0)
        # Downsampling samples inside the native feather, so its first output
        # pixel need not have exactly zero coverage. The original is identical.
        torch.testing.assert_close(result[a][0,0],glob[0,0],rtol=0,atol=1e-5)


@pytest.mark.parametrize('topology',[5,9])
def test_native_grid_outer_edge_has_exact_zero_tile_coverage(topology):
    device='cuda:0' if torch.cuda.is_available() else 'cpu'
    coords=publication_windows((896,980),topology)
    glob=torch.full((896,980),.9,device=device)
    tiles=torch.full((len(coords),448,448),.25,device=device)
    for result in blend_alphas(glob,tiles,coords,(896,980),glob.shape,(.5,.65)).values():
        torch.testing.assert_close(result[0],glob[0],rtol=0,atol=0)
        torch.testing.assert_close(result[-1],glob[-1],rtol=0,atol=0)
        torch.testing.assert_close(result[:,0],glob[:,0],rtol=0,atol=0)
        torch.testing.assert_close(result[:,-1],glob[:,-1],rtol=0,atol=0)
