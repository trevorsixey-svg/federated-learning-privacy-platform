import numpy as np
import pytest

from federated_ai.aggregation import pairwise_masked_average, weighted_average
from federated_ai.data import dirichlet_partition, generate_dataset
from federated_ai.privacy import gaussian_rdp_epsilon
from federated_ai.simulation import run_experiment

def test_synthetic_dataset_is_reproducible():
    first=generate_dataset(seed=12)
    second=generate_dataset(seed=12)
    for left,right in zip(first,second,strict=True):
        np.testing.assert_array_equal(left,right)

def test_dirichlet_partition_preserves_all_records():
    x,y,_,_=generate_dataset(n_samples=600,seed=7)
    clients=dirichlet_partition(x,y,n_clients=5,alpha=.3,seed=9)
    assert sum(len(labels) for _,labels in clients)==len(y)
    assert all(len(labels)>0 for _,labels in clients)

def test_partition_has_no_duplicate_records():
    x,y,_,_=generate_dataset(n_samples=600,seed=7)
    clients=dirichlet_partition(x,y,n_clients=4,alpha=.5,seed=9)
    all_rows=np.concatenate([client_x for client_x,_ in clients],axis=0)
    assert len(all_rows)==len(x)
    assert len(np.unique(all_rows,axis=0))==len(x)

def test_pairwise_masks_cancel_to_weighted_average():
    updates=[np.array([1.,2.]),np.array([3.,-1.]),np.array([.5,4.])]
    counts=[10,20,30]
    expected=weighted_average(updates,counts)
    actual=pairwise_masked_average(updates,counts,seed=22)
    np.testing.assert_allclose(actual,expected,atol=1e-12)

def test_privacy_estimate_decreases_with_more_noise():
    low_noise=gaussian_rdp_epsilon(.8,steps=20,delta=1e-5)
    high_noise=gaussian_rdp_epsilon(2.,steps=20,delta=1e-5)
    assert high_noise<low_noise

def test_zero_noise_has_no_finite_privacy_guarantee():
    assert np.isinf(gaussian_rdp_epsilon(0.,steps=10))
    assert gaussian_rdp_epsilon(1.,steps=0)==0.

def test_experiment_returns_finite_metrics_and_complete_history():
    result=run_experiment(n_samples=500,n_clients=3,rounds=3,local_epochs=1,alpha=.5,seed=3)
    assert len(result["history"])==3
    assert result["comparison"]["roc_auc"].between(0,1).all()
    assert result["summary"]["train_records"]+result["summary"]["test_records"]==500

def test_fedprox_and_private_training_run():
    result=run_experiment(n_samples=500,n_clients=3,rounds=2,local_epochs=1,algorithm="FedProx",dp_enabled=True,noise_multiplier=1.5,seed=4)
    assert result["summary"]["algorithm"]=="FedProx"
    assert result["summary"]["privacy"]["epsilon_estimate"]>0

def test_invalid_partition_parameters_are_rejected():
    x,y,_,_=generate_dataset(n_samples=400)
    with pytest.raises(ValueError):
        dirichlet_partition(x,y,n_clients=1)
    with pytest.raises(ValueError):
        dirichlet_partition(x,y,n_clients=3,alpha=0)

def test_aggregation_rejects_invalid_weights():
    with pytest.raises(ValueError):
        weighted_average([np.ones(2)],[0])


def test_privacy_utility_sweep_uses_matched_experiment_settings():
    from federated_ai.simulation import run_privacy_sweep

    sweep = run_privacy_sweep(
        noise_multipliers=[1.5, 0.0, 0.8],
        n_samples=500,
        n_clients=3,
        rounds=2,
        local_epochs=1,
        alpha=0.5,
        algorithm="FedAvg",
        seed=29,
    )
    assert sweep["noise_multiplier"].tolist() == [0.0, 0.8, 1.5]
    assert not bool(sweep.iloc[0]["dp_enabled"])
    assert np.isnan(sweep.iloc[0]["epsilon_estimate"])
    assert sweep.iloc[1]["epsilon_estimate"] > 0
    assert sweep.iloc[2]["epsilon_estimate"] > 0
    assert sweep["accuracy"].between(0, 1).all()
    assert sweep["seed"].nunique() == 1
