import numpy as np 
import matplotlib.pyplot as plt 
import csv 

try: 
    from IPython import get_ipython 
    ipython = get_ipython() 
    if ipython is not None: 
        ipython.run_line_magic('matplotlib', 'inline') 
except ImportError: 
    pass 
 
X = []  
Y = []  

with open("LWR.csv", "r") as file: 
    reader = csv.reader(file) 
    next(reader)  # skip header 
    for row in reader: 
        X.append(float(row[0])) 
        Y.append(float(row[1])) 

X = np.array(X) 
Y = np.array(Y) 

def locally_weighted_regression(x_query, X, Y, tau=0.2): 
    m = len(X) 
    W = np.zeros((m, m)) 
     
    for i in range(m): 
        W[i,i] = np.exp(- (x_query - X[i])**2 / (2 * tau**2)) 
     
    X_mat = np.vstack((np.ones(m), X)).T 
    Y_mat = Y.reshape(-1,1) 
     
    XTWX = X_mat.T @ W @ X_mat 
    if np.linalg.det(XTWX) == 0.0: 
        theta = np.linalg.pinv(XTWX) @ X_mat.T @ W @ Y_mat 
    else: 
        theta = np.linalg.inv(XTWX) @ X_mat.T @ W @ Y_mat 
     
    x_query_vec = np.array([1, x_query]) 
    y_pred = x_query_vec @ theta 

    return y_pred[0] 

Y_pred = [locally_weighted_regression(xq, X, Y, tau=0.2) for xq in X] 
plt.figure(figsize=(8,5)) 
plt.scatter(X, Y, color='red', label='Actual Salary Data') 
plt.plot(X, Y_pred, color='blue', label='LWR Fit') 
plt.xlabel("Years of Experience")     # X-axis label
plt.ylabel("Salary (USD)")            # Y-axis label
plt.title("Salary vs Years of Experience (LWR)")  # Plot title
plt.legend() 
plt.show()