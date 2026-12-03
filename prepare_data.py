from argparse import ArgumentParser
from src.data import build_cache
p=ArgumentParser(description='Create research cache from original Jun Cheng MATLAB files')
p.add_argument('--input',required=True,help='Folder containing extracted .mat files from all four ZIP archives')
p.add_argument('--output',default='data/cheng_224.npz')
p.add_argument('--size',type=int,default=224)
a=p.parse_args()
build_cache(a.input,a.output,a.size)
