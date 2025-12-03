import os
os.environ['MKL_THREADING_LAYER'] = 'GNU'
from sklearn.ensemble import RandomForestClassifier
print("RF Imported")
clf = RandomForestClassifier()
print("RF Initialized")

