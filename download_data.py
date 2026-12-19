import glob
import shutil

import kagglehub

path = kaggle_hub.dataset_download("ealaxi/paysim1")
csv_file = glob.glob(f"{path}/*.csv")[0]
shutil.copy(csv_file, "paysim.csv")
print("Saved paysim.csv")
