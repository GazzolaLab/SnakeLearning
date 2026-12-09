import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--isotropic', action='store_true')
parser.add_argument('--an-isotropic', dest='feature', action='store_false')
parser.set_defaults(isotropic=False)

args = parser.parse_args()


if __name__ == "__main__":
    print(args.isotropic)