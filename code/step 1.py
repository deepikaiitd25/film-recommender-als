import os
import numpy as np
import matplotlib
matplotlib.use("Agg") # draw into a picture file, don't open a window
import matplotlib.pyplot as plt

# ======================= the maths =======================

def objective(viewer_ids,film_ids,known_ratings,viewer_vectors,film_vectors,penalty_weight):
    # part 1: squared error, only over the ratings we know
    total_error=0
    for v,f,real_rating in zip(viewer_ids,film_ids,known_ratings):
        prediction=np.dot(viewer_vectors[v],film_vectors[f])
        total_error+=(real_rating-prediction)**2
    # part 2: penalty for big numbers in all the vectors
    penalty=penalty_weight*(np.sum(viewer_vectors**2)+np.sum(film_vectors**2))
    return total_error+penalty

def group_ratings(viewer_ids,film_ids,known_ratings,n_viewers,n_films):
    # for every viewer, a list of (film, rating) they gave
    # for every film, a list of (viewer, rating) it received
    ratings_of_viewer=[[] for _ in range(n_viewers)]
    ratings_of_film=[[] for _ in range(n_films)]
    for v,f,r in zip(viewer_ids,film_ids,known_ratings):
        ratings_of_viewer[v].append((f,r))
        ratings_of_film[f].append((v,r))
    return ratings_of_viewer,ratings_of_film

def update_vectors(ratings_of_each,frozen_vectors,penalty_weight): # This is algo for one sweep
    """ # Finds the best vector for every viewer (or every film) while the other side stays frozen.
    # ratings_of_each: one list per viewer. Each list holds pairs (film number, rating they gave).
    # frozen_vectors:  the table of film vectors, one row per film. These are NOT changed here.
    # d = how many numbers each vector has (the number of columns of the frozen table) """
  
    d=frozen_vectors.shape[1]
    new_vectors=np.zeros((len(ratings_of_each),d)) # an empty table to fill with answers: one row per viewer, d columns, all zeros for now
    for x in range(len(ratings_of_each)): # this loop goes over each viewer one by one
        pairs=ratings_of_each[x] # this viewer's own list of (film number, rating) pairs
        if len(pairs)==0:
            continue                                   # rated nothing: vector stays zero
        film_indices=[pair[0] for pair in pairs]
        ratings=np.array([pair[1] for pair in pairs])
        inputs=frozen_vectors[film_indices]           # one row per rating
        left_side=inputs.T@inputs+penalty_weight*np.identity(d) #.T means transpose
        right_side=inputs.T@ratings
        new_vectors[x]=np.linalg.solve(left_side,right_side) # solve left_side * p = right_side for p. That p is this viewer's best vector.
    return new_vectors

def run_als(viewer_ids,film_ids,known_ratings,n_viewers,n_films,d,penalty_weight,n_sweeps,seed=0):
    rng=np.random.default_rng(seed)
    viewer_vectors=0.1*rng.standard_normal((n_viewers,d))     # small random start
    film_vectors=0.1*rng.standard_normal((n_films,d))
    ratings_of_viewer,ratings_of_film=group_ratings(viewer_ids,film_ids,known_ratings,n_viewers,n_films)

    objective_history=[objective(viewer_ids,film_ids,known_ratings,viewer_vectors,film_vectors,penalty_weight)]
    for sweep in range(n_sweeps):
        # first half: freeze the film vectors, solve every viewer
        viewer_vectors=update_vectors(ratings_of_viewer,film_vectors,penalty_weight)
        objective_history.append(objective(viewer_ids,film_ids,known_ratings,viewer_vectors,film_vectors,penalty_weight))
      
        # second half: freeze the viewer vectors, solve every film
        film_vectors=update_vectors(ratings_of_film,viewer_vectors,penalty_weight)
        objective_history.append(objective(viewer_ids,film_ids,known_ratings,viewer_vectors,film_vectors,penalty_weight))
    return viewer_vectors,film_vectors,objective_history


# ======================= the run =======================

# the repo folder, so the script works from anywhere
repo_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..")

# ---- 1. hand check: one viewer, film numbers 1 and 2, ratings 3 and 5, penalty 1. Answer must be 13/6
film_numbers=np.array([[1.0],[2.0]])
viewer_ratings=[[(0,3.0),(1,5.0)]]
answer=update_vectors(viewer_ratings,film_numbers,1.0)[0,0]
print("hand check: code gives",answer," 13/6 =",13/6)
assert abs(answer-13/6)<1e-12

# ---- 2. load the toy table (blank cells become nan)
table=np.genfromtxt(os.path.join(repo_folder,"data","toy_ratings.csv"),delimiter=",",skip_header=1)
ratings_grid=table[:,1:]                       # drop the first column (viewer number)
n_viewers,n_films=ratings_grid.shape

viewer_ids=[]
film_ids=[]
known_ratings=[]
for v in range(n_viewers):
    for f in range(n_films):
        if not np.isnan(ratings_grid[v,f]):    # only cells that have a rating
            viewer_ids.append(v)
            film_ids.append(f)
            known_ratings.append(ratings_grid[v,f])
print("viewers",n_viewers,"films",n_films,"known ratings",len(known_ratings))

# ---- 3. run ALS
d=2
penalty_weight=0.1
n_sweeps=40
viewer_vectors,film_vectors,objective_history=run_als(viewer_ids,film_ids,known_ratings,n_viewers,n_films,d,penalty_weight,n_sweeps)

# ---- 4. the objective must not increase after either half of a sweep
for k in range(len(objective_history)-1):
    before=objective_history[k]
    after=objective_history[k+1]
    assert after<=before+1e-9,("objective went up at half-step",k)
print("objective at start:",round(objective_history[0],3)," at end:",round(objective_history[-1],3)," never increased: True")

# ---- 5. compare real and predicted ratings
predictions=viewer_vectors@film_vectors.T
print("\nknown cells: real vs predicted")
for v,f in zip(viewer_ids,film_ids):
    print("viewer",v,"film",f,"real",ratings_grid[v,f],"predicted",round(predictions[v,f],2))
print("\nguesses for the empty cells")
for v in range(n_viewers):
    for f in range(n_films):
        if np.isnan(ratings_grid[v,f]):
            print("viewer",v,"film",f,"guess",round(predictions[v,f],2))

# ---- 6. plot
os.makedirs(os.path.join(repo_folder,"figures"),exist_ok=True)
plt.figure(figsize=(6,4))
plt.plot(range(len(objective_history)),objective_history,marker="o",markersize=3)
plt.xlabel("half-sweeps (odd = viewer update, even = film update)")
plt.ylabel("objective")
plt.title("ALS on the toy table (d=%d, penalty=%s)"%(d,penalty_weight))
plt.grid(alpha=0.3)
plt.tight_layout()
save_path=os.path.join(repo_folder,"figures","objective_vs_sweep.png")
plt.savefig(save_path,dpi=150)
print("\nsaved",os.path.abspath(save_path))
