"""Replay the four one-CT-per-map U-Net arms; no generator or data selection."""
from argparse import ArgumentParser
from pathlib import Path

import utility as u

ARMS=('bridge_58442','direct_58442','bridge_158442','direct_158442')
ORIGINAL_LOAD=u.load_fit


def load_one(r,location,arm,device,check_only=False):
    assert arm in ARMS
    real,_=ORIGINAL_LOAD(r,location,'real_D4',device,check_only)
    source=u.read(location)['fit'];root=location.resolve().parent
    bank=[]
    for i,(entry,h) in enumerate(zip(source,r['single_draw_hashes'][arm],strict=True)):
        assert 'B' not in entry, 'One native auxiliary image per map; only A is allowed.'
        v=u.generated(root,entry['A'],h)
        if not check_only:bank.append((u.resize(v,device),*real[i][1:]))
    # Both slots refer to the very same loaded image, but keep their distinct D4 events.
    return real,(bank,bank)


def setup():
    u.P=u.HOME/'ONE_CT_UTILITY_4992.json';u.ARMS=ARMS;u.load_fit=load_one
    r=u.contract()
    assert tuple(sorted(r['single_draw_hashes']))==tuple(sorted(ARMS))
    assert all(len(v)==len(set(v))==104 for v in r['single_draw_hashes'].values())
    return r


def main():
    a=ArgumentParser(description=__doc__);a.add_argument('mode',choices=('check','fixture','train','score'))
    a.add_argument('--data-map',type=Path);a.add_argument('--output',type=Path)
    a.add_argument('--arm',choices=ARMS,default=ARMS[0]);a.add_argument('--seed',type=int,choices=u.SEEDS,default=42)
    a.add_argument('--updates',type=int,choices=(2,4992),default=4992);x=a.parse_args();r=setup()
    if x.mode=='fixture':u.fixture(r)
    elif x.mode=='check':
        if x.data_map:
            u.torch.set_num_threads(1);load_one(r,x.data_map,x.arm,'cpu',True)
            print(x.arm,'104 exact processed label/cache pairs and 104 exact auxiliary CTs; no updates.')
        else:print('All 48 frozen U-Net epoch schedules, three seeds, four arms.')
    elif x.data_map is None or x.output is None:a.error('Use --data-map and --output.')
    elif x.mode=='train':u.train(r,x.data_map,x.output,x.arm,x.seed,x.updates)
    else:u.score(r,x.data_map,x.output)


if __name__=='__main__':main()
