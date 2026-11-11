import argparse
from weight_space_repair.native import configure
from weight_space_repair.transport_causal import run
p=argparse.ArgumentParser();p.add_argument('contract');a=p.parse_args()
configure();run(a.contract)
