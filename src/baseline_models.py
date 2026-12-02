"""Small dependency-free reference baselines for restricted offline environments."""
import math

# Feature scaling fitted on training rows only; calendar terms have fixed ranges.
def standardize(train, valid):
    means=[sum(row[j] for row in train)/len(train) for j in range(len(train[0]))]
    scales=[math.sqrt(sum((row[j]-means[j])**2 for row in train)/len(train)) or 1.0 for j in range(len(means))]
    transform=lambda rows:[[1.0]+[(r[j]-means[j])/scales[j] for j in range(len(means))] for r in rows]
    return transform(train),transform(valid),means,scales

def linear_fit(x,y,alpha=0.0):
    # QR via reorthogonalized modified Gram-Schmidt, rank-deficient columns set to zero.
    if not alpha:
        n=len(x); p=len(x[0]); q=[]; R=[[0.0]*p for _ in range(p)]
        for j in range(p):
            v=[row[j] for row in x]
            for sweep in range(2):
                for k,basis in enumerate(q):
                    z=sum(a*b for a,b in zip(v,basis)); R[k][j]+=z
                    v=[a-z*b for a,b in zip(v,basis)]
            norm=math.sqrt(sum(a*a for a in v))
            if norm<1e-9: q.append([0.0]*n);continue
            R[j][j]=norm;q.append([a/norm for a in v])
        rhs=[sum(a*b for a,b in zip(col,y)) for col in q]
        beta=[0.0]*p
        for j in reversed(range(p)):
            if R[j][j]:beta[j]=(rhs[j]-sum(R[j][k]*beta[k] for k in range(j+1,p)))/R[j][j]
        return beta
    p=len(x[0]); A=[[sum(row[i]*row[j] for row in x)+(alpha if i==j and i else 0.0) for j in range(p)] for i in range(p)]
    b=[sum(row[j]*v for row,v in zip(x,y)) for j in range(p)]
    # Partial-pivot Gaussian elimination on the regularized Gram system.
    for j in range(p):
        pivot=max(range(j,p),key=lambda k:abs(A[k][j]))
        A[j],A[pivot]=A[pivot],A[j];b[j],b[pivot]=b[pivot],b[j]
        if abs(A[j][j])<1e-12: raise ValueError('singular regularized system')
        for k in range(j+1,p):
            factor=A[k][j]/A[j][j]
            for l in range(j+1,p): A[k][l]-=factor*A[j][l]
            b[k]-=factor*b[j]
    beta=[0.0]*p
    for j in reversed(range(p)):
        beta[j]=(b[j]-sum(A[j][k]*beta[k] for k in range(j+1,p)))/A[j][j]
    return beta

def linear_predict(x,beta):return [sum(a*b for a,b in zip(row,beta)) for row in x]

def _tree(x,y,depth,min_leaf=20):
    mean=sum(y)/len(y)
    if depth==0 or len(y)<2*min_leaf:return ('leaf',mean)
    best=(float('inf'),None,None)
    for j in range(len(x[0])):
        order=sorted(range(len(y)),key=lambda i:x[i][j]);tot=sum(y);sq=sum(v*v for v in y);left=left_sq=0.0
        # scan all distinct splits; O(p*n log n) at each node
        for k,idx in enumerate(order[:-1]):
            v=y[idx];left+=v;left_sq+=v*v
            if k+1<min_leaf or len(y)-k-1<min_leaf or x[idx][j]==x[order[k+1]][j]:continue
            right=tot-left; loss=left_sq-left*left/(k+1)+sq-left_sq-right*right/(len(y)-k-1)
            if loss<best[0]:best=(loss,j,(x[idx][j]+x[order[k+1]][j])/2)
    _,j,cut=best
    if j is None:return ('leaf',mean)
    lo=[i for i,row in enumerate(x) if row[j]<=cut];hi=[i for i,row in enumerate(x) if row[j]>cut]
    return ('node',j,cut,_tree([x[i] for i in lo],[y[i] for i in lo],depth-1,min_leaf),_tree([x[i] for i in hi],[y[i] for i in hi],depth-1,min_leaf))

def tree_predict(node,row):
    while node[0]=='node':node=node[3] if row[node[1]]<=node[2] else node[4]
    return node[1]

def boost_fit(x,y,n_estimators,learning_rate,depth,min_leaf=20):
    intercept=sum(y)/len(y); fitted=[intercept]*len(y); trees=[]
    for _ in range(n_estimators):
        tree=_tree(x,[a-b for a,b in zip(y,fitted)],depth,min_leaf)
        fitted=[v+learning_rate*tree_predict(tree,row) for v,row in zip(fitted,x)]
        trees.append(tree)
    return intercept,trees

def boost_predict(x,model,rate):
    intercept,trees=model
    return [intercept+rate*sum(tree_predict(tree,row) for tree in trees) for row in x]

def metrics(y,raw):
    if not y or len(y)!=len(raw) or any(not math.isfinite(p) for p in raw):raise ValueError('invalid metric inputs')
    e=[a-max(0.0,b) for a,b in zip(y,raw)]
    return {'n':len(y),'mae':sum(map(abs,e))/len(e),'rmse':math.sqrt(sum(v*v for v in e)/len(e)),'bias':sum(e)/len(e),'negative_raw':sum(v<0 for v in raw)}
