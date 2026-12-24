import os
import numpy as np

repo_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..")
data_folder=os.path.join(repo_folder,"data","ml-100k")

n_viewers=943
n_films=1682


def load_ratings(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError("missing "+file_path+" - download ml-100k.zip from grouplens.org and unzip it inside the data folder")
    raw=np.loadtxt(file_path,dtype=int)
    viewer_ids=raw[:,0]-1
    film_ids=raw[:,1]-1
    ratings=raw[:,2].astype(float)
    return viewer_ids,film_ids,ratings


def split_validation(viewer_ids,film_ids,ratings,validation_fraction,seed):
    rng=np.random.default_rng(seed)
    shuffled_rows=rng.permutation(len(ratings))
    n_validation=int(round(validation_fraction*len(ratings)))
    validation_rows=shuffled_rows[:n_validation]
    training_rows=shuffled_rows[n_validation:]
    training=(viewer_ids[training_rows],film_ids[training_rows],ratings[training_rows])
    validation=(viewer_ids[validation_rows],film_ids[validation_rows],ratings[validation_rows])
    return training,validation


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


base_viewers,base_films,base_ratings=load_ratings(os.path.join(data_folder,"u1.base"))
test_viewers,test_films,test_ratings=load_ratings(os.path.join(data_folder,"u1.test"))
print("u1.base ratings:",len(base_ratings)," u1.test ratings:",len(test_ratings))
print("viewer ids from",base_viewers.min(),"to",base_viewers.max()," film ids from",base_films.min(),"to",base_films.max())

training,validation=split_validation(base_viewers,base_films,base_ratings,0.1,seed=0)
train_viewers,train_films,train_ratings=training
valid_viewers,valid_films,valid_ratings=validation
print("training:",len(train_ratings)," validation:",len(valid_ratings)," test:",len(test_ratings))

film_means,film_counts,overall_mean=fit_film_means(train_films,train_ratings,n_films)
viewer_counts=count_ratings(train_viewers,n_viewers)
print("\noverall training mean rating:",round(overall_mean,3))
print("films with no training rating:",int(np.sum(film_counts==0))," viewers with no training rating:",int(np.sum(viewer_counts==0)))

print("\nbaselines on the validation ratings")
print("  overall mean for everything:  RMSE",round(rmse(np.full(len(valid_ratings),overall_mean),valid_ratings),4))
print("  film training mean:           RMSE",round(rmse(film_means[valid_films],valid_ratings),4))

full_film_means,full_film_counts,full_overall_mean=fit_film_means(base_films,base_ratings,n_films)
full_viewer_counts=count_ratings(base_viewers,n_viewers)
print("\nbaselines on the test ratings (means from all of u1.base)")
print("  overall mean for everything:  RMSE",round(rmse(np.full(len(test_ratings),full_overall_mean),test_ratings),4))
print("  film training mean:           RMSE",round(rmse(full_film_means[test_films],test_ratings),4))

unseen_film_in_test=int(np.sum(full_film_counts[test_films]==0))
unseen_viewer_in_test=int(np.sum(full_viewer_counts[test_viewers]==0))
print("\ntest ratings whose film has no training rating:",unseen_film_in_test)
print("test ratings whose viewer has no training rating:",unseen_viewer_in_test)

fake_viewer_vectors=np.ones((n_viewers,2))
fake_film_vectors=np.ones((n_films,2))
fake_viewer_counts=np.ones(n_viewers,dtype=int)
fake_film_counts=np.ones(n_films,dtype=int)
fake_viewer_counts[0]=0
fake_film_counts[1]=0
fake_means=np.full(n_films,3.5)
check=predict_with_fallback(np.array([0,1,1,2]),np.array([0,0,1,2]),fake_viewer_vectors,fake_film_vectors,fake_viewer_counts,fake_film_counts,fake_means)
print("\nfallback check, predictions for 4 test pairs:",check)
assert check[0]==3.5
assert check[1]==2.0
assert check[2]==3.5
assert check[3]==2.0
print("fallback rule works: untrained viewer or film gets the film mean, otherwise the dot product, clipped to 1..5")