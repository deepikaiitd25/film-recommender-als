import os
import numpy as np

repo_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..")
data_folder=os.path.join(repo_folder,"data","ml-100k")

n_viewers=943
n_films=1682

def load_ratings(file_path):
    raw=np.loadtxt(file_path,dtype=int)
    return raw[:,0]-1,raw[:,1]-1,raw[:,2].astype(float)

def count_ratings(ids,n_items):
    counts=np.zeros(n_items,dtype=int)
    for i in ids:
        counts[i]+=1
    return counts

def fit_film_means(film_ids,ratings,n_films):
    rating_sums=np.zeros(n_films)
    for f,r in zip(film_ids,ratings):
        rating_sums[f]+=r
    film_counts=count_ratings(film_ids,n_films)
    overall_mean=ratings.mean()
    film_means=np.full(n_films,overall_mean)
    seen=film_counts>0
    film_means[seen]=rating_sums[seen]/film_counts[seen]
    return film_means,film_counts,overall_mean

def rmse(predictions,real_ratings):
    return float(np.sqrt(np.mean((predictions-real_ratings)**2)))

def predict_with_fallback(viewer_ids,film_ids,viewer_vectors,film_vectors,viewer_counts,film_counts,film_means):
    predictions=film_means[film_ids].copy()
    both_trained=(viewer_counts[viewer_ids]>0)&(film_counts[film_ids]>0)
    dot_products=np.sum(viewer_vectors[viewer_ids]*film_vectors[film_ids],axis=1)
    predictions[both_trained]=dot_products[both_trained]
    return np.clip(predictions,1,5)

def group_ratings(owner_ids,other_ids,ratings,n_owners):
    groups=[[] for _ in range(n_owners)]
    for owner,other,rating in zip(owner_ids,other_ids,ratings):
        groups[owner].append((other,rating))
    return groups

def update_vectors(groups,frozen_vectors,penalty_weight):
    d=frozen_vectors.shape[1]
    new_vectors=np.zeros((len(groups),d))
    for k,group in enumerate(groups):
        if len(group)==0:
            continue
        others=np.array([pair[0] for pair in group])
        given_ratings=np.array([pair[1] for pair in group])
        inputs=frozen_vectors[others]
        left_side=inputs.T@inputs+penalty_weight*np.identity(d)
        right_side=inputs.T@given_ratings
        new_vectors[k]=np.linalg.solve(left_side,right_side)
    return new_vectors

def objective(viewer_ids,film_ids,ratings,viewer_vectors,film_vectors,penalty_weight):
    predicted=np.sum(viewer_vectors[viewer_ids]*film_vectors[film_ids],axis=1)
    error_part=np.sum((ratings-predicted)**2)
    penalty_part=penalty_weight*(np.sum(viewer_vectors**2)+np.sum(film_vectors**2))
    return float(error_part+penalty_part)

def run_als(training,d,penalty_weight,n_sweeps,seed):
    viewer_ids,film_ids,ratings=training
    rng=np.random.default_rng(seed)
    viewer_vectors=0.1*rng.standard_normal((n_viewers,d))
    film_vectors=0.1*rng.standard_normal((n_films,d))
    ratings_of_viewers=group_ratings(viewer_ids,film_ids,ratings,n_viewers)
    ratings_of_films=group_ratings(film_ids,viewer_ids,ratings,n_films)
    objective_history=[objective(viewer_ids,film_ids,ratings,viewer_vectors,film_vectors,penalty_weight)]
    sweep_ends=[]
    for sweep in range(n_sweeps):
        viewer_vectors=update_vectors(ratings_of_viewers,film_vectors,penalty_weight)
        objective_history.append(objective(viewer_ids,film_ids,ratings,viewer_vectors,film_vectors,penalty_weight))
        film_vectors=update_vectors(ratings_of_films,viewer_vectors,penalty_weight)
        objective_history.append(objective(viewer_ids,film_ids,ratings,viewer_vectors,film_vectors,penalty_weight))
        sweep_ends.append((viewer_vectors,film_vectors))
    return objective_history,sweep_ends

train_viewers,train_films,train_ratings=load_ratings(os.path.join(data_folder,"u1.base"))
test_viewers,test_films,test_ratings=load_ratings(os.path.join(data_folder,"u1.test"))
full_training=(train_viewers,train_films,train_ratings)

film_means,film_counts,overall_mean=fit_film_means(train_films,train_ratings,n_films)
viewer_counts=count_ratings(train_viewers,n_viewers)

baseline_predictions=film_means[test_films]
print("film-mean baseline, test RMSE:",round(rmse(baseline_predictions,test_ratings),4))

chosen_penalty={2:2,5:5,10:5}
n_sweeps=20
model_predictions={}

print("d  penalty  test RMSE")
for d,penalty_weight in chosen_penalty.items():
    objective_history,sweep_ends=run_als(full_training,d,penalty_weight,n_sweeps,0)
    for i in range(1,len(objective_history)):
        assert objective_history[i]<=objective_history[i-1]+1e-6
    viewer_vectors,film_vectors=sweep_ends[-1]
    predictions=predict_with_fallback(test_viewers,test_films,viewer_vectors,film_vectors,viewer_counts,film_counts,film_means)
    model_predictions[d]=predictions
    print(d,penalty_weight,round(rmse(predictions,test_ratings),4))

ratings_of_test_films=film_counts[test_films]
groups=[("no training ratings",ratings_of_test_films==0),("1 to 20 ratings",(ratings_of_test_films>=1)&(ratings_of_test_films<=20)),("more than 20",ratings_of_test_films>20)]

print("films by training ratings | test ratings | baseline | d=2 | d=5 | d=10")
for name,mask in groups:
    if mask.sum()==0:
        continue
    baseline_score=rmse(baseline_predictions[mask],test_ratings[mask])
    scores=[round(rmse(model_predictions[d][mask],test_ratings[mask]),4) for d in [2,5,10]]
    print(name,"|",int(mask.sum()),"|",round(baseline_score,4),"|",scores[0],"|",scores[1],"|",scores[2])