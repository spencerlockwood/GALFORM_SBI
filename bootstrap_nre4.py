"""Bootstrap the GALFORM training runs: how much do the NPE and NRE posteriors change with a different set of runs?
(Step 19 of NRE_home_build.ipynb; written 22 Dec 2026, from the supervisor's suggestion.)

One bootstrap repeat b:
  1. draw len(pool) runs WITH replacement from the pool (the train + validation runs of step 6), so some runs are
     picked twice or more and about 37% are not picked at all;
  2. the runs NOT picked ("out-of-bag") are the validation runs that decide when training stops;
  3. make N_AUG noisy copies of every drawn run (a run drawn twice gets two independent sets of noise);
  4. train ONE NPE flow and ONE NRE classifier, with exactly the settings of steps 8 and 13;
  5. posterior for the real data: NPE samples straight from the flow; NRE by importance sampling
     (N_PRIOR prior draws, each weighted by r).
The spread of the 16th / 84th percentiles over the repeats is the error on the 68% range; stacking the repeats
gives a smoother "bagged" posterior. The notebook (step 19b) reads the results.

Input : the .npz written by step 19a of the notebook (one per dataset).
Output: <out_dir>/<dataset>_worker<w>.npz, one file per worker, rewritten after every finished repeat (so a job
        that hits its time limit keeps what it has done, and a rerun carries on from there).

    python bootstrap_nre4.py --inputs IN.npz --out-dir DIR --n-boot 100 --workers 8 --threads 4
    python bootstrap_nre4.py --inputs IN.npz --out-dir DIR --test      # tiny settings, 1 repeat: checks the code runs
"""
import argparse
import json
import os
import time

import numpy as np


def train(method, th_tr, x_tr, th_va, x_va, settings, member_seed, prior):
    """Same procedure as train_npe (8a) / train_nre (13a): our own run-level validation split."""
    import torch
    from sbi.inference import NPE, NRE_A
    from sbi.neural_nets import posterior_nn, classifier_nn
    th_all = torch.tensor(np.concatenate([th_tr, th_va]), dtype=torch.float32)
    x_all = torch.tensor(np.concatenate([x_tr, x_va]), dtype=torch.float32)
    torch.manual_seed(member_seed)
    if method == "npe":
        net_args, train_args = settings["npe_net_args"], settings["npe_train_args"]
        inference = NPE(prior=prior, density_estimator=posterior_nn(**net_args), show_progress_bars=False)
    else:
        net_args, train_args = settings["nre_net_args"], settings["nre_train_args"]
        inference = NRE_A(prior=prior, classifier=classifier_nn(**net_args), show_progress_bars=False)
    inference.append_simulations(th_all, x_all)
    inference._best_val_loss = float("inf")
    inference.train(max_num_epochs=-1, training_batch_size=train_args["training_batch_size"],
                    learning_rate=train_args["learning_rate"])
    inference.train_indices = torch.arange(len(x_tr))
    inference.val_indices = torch.arange(len(x_tr), len(x_tr) + len(x_va))
    inference.train(resume_training=True, max_num_epochs=settings["max_epochs"], **train_args)
    s = inference.summary
    scale = train_args["training_batch_size"] if method == "nre" else 1    # sbi 0.23 divides the NRE loss by the batch size
    net = inference._neural_net
    net.eval()
    return net, scale * np.min(s["validation_loss"]), s["epochs_trained"][-1]


def npe_posterior(net, x_obs, n_samples, low, high):
    """Samples inside the prior box (as npe_sample in 9a), and the fraction that landed inside."""
    import torch
    cond = torch.tensor(x_obs, dtype=torch.float32)[None, :]
    lo, hi = torch.tensor(low, dtype=torch.float32), torch.tensor(high, dtype=torch.float32)
    kept, n_kept, n_drawn = [], 0, 0
    with torch.no_grad():
        while n_kept < n_samples:
            th = net.sample((max(2 * n_samples, 2000),), condition=cond)[:, 0]
            ok = th[((th >= lo) & (th <= hi)).all(dim=1)]
            kept.append(ok)
            n_kept, n_drawn = n_kept + len(ok), n_drawn + len(th)
            if n_drawn > 2_000_000:
                return None, n_kept / n_drawn
    return torch.cat(kept)[:n_samples].numpy(), n_kept / n_drawn


def nre_posterior(net, x_obs, n_prior, n_samples, low, high, rng):
    """Importance sampling: prior draws weighted by r(theta, x_obs). Returns resampled thetas, the weighted
    16/50/84 percentiles, and the effective sample size."""
    import torch
    draws = rng.uniform(low, high, size=(n_prior, len(low))).astype(np.float32)
    lr = []
    with torch.no_grad():
        for a in range(0, n_prior, 100_000):
            th = torch.tensor(draws[a:a + 100_000])
            xx = torch.tensor(np.repeat(x_obs[None, :], len(th), axis=0), dtype=torch.float32)
            lr.append(net(th, xx).numpy().ravel())
    lr = np.concatenate(lr)
    w = np.exp(lr - lr.max())
    w /= w.sum()
    pct = np.empty((3, len(low)))
    for j in range(len(low)):
        order = np.argsort(draws[:, j])
        cw = np.cumsum(w[order])
        pct[:, j] = np.interp([0.16, 0.5, 0.84], cw / cw[-1], draws[order, j])
    pick = rng.choice(n_prior, size=n_samples, replace=True, p=w)
    return draws[pick], pct, 1.0 / np.sum(w ** 2)


def one_repeat(b, inp, settings, prior):
    import torch
    seed = int(inp["seed"])
    rng = np.random.default_rng(seed + 10_000 + b)          # repeat b is the same whichever worker runs it
    pool, x, theta, sigma_x = inp["pool_idx"], inp["x"], inp["theta"], inp["sigma_x"]
    n_aug = settings["n_aug"]
    drawn = rng.choice(pool, size=len(pool), replace=True)
    oob = np.setdiff1d(pool, drawn)

    def copies(idx):
        clean = x[idx]
        noise = rng.normal(0.0, 1.0, size=(len(idx), n_aug, clean.shape[1])) * sigma_x
        return np.repeat(theta[idx], n_aug, axis=0), (clean[:, None, :] + noise).reshape(-1, clean.shape[1])

    th_tr, x_tr = copies(drawn)
    th_va, x_va = copies(oob)
    out = dict(b=b, n_unique=len(np.unique(drawn)), n_oob=len(oob))
    low, high = inp["prior_low"], inp["prior_high"]
    for method in ("npe", "nre"):
        t0 = time.time()
        net, best_val, epochs = train(method, th_tr, x_tr, th_va, x_va, settings,
                                      seed + 10_000 + 1000 * b + (method == "nre"), prior)
        torch.manual_seed(seed + b)
        if method == "npe":
            s, acc = npe_posterior(net, inp["x_obs"], settings["n_samples"], low, high)
            if s is None:                                    # flow almost never lands inside the prior
                s = np.full((settings["n_samples"], len(low)), np.nan)
            pct = np.percentile(s, [16, 50, 84], axis=0)
            extra = acc
        else:
            s, pct, extra = nre_posterior(net, inp["x_obs"], settings["n_prior"], settings["n_samples"], low, high, rng)
        out.update({f"{method}_samples": s.astype(np.float32), f"{method}_pct": pct, f"{method}_best_val": best_val,
                    f"{method}_epochs": epochs, f"{method}_seconds": time.time() - t0,
                    ("npe_inside" if method == "npe" else "nre_ess"): extra})
    return out


def save(path, results):
    """One file per worker; written to a temporary name, then renamed, so it's never half-written."""
    keys = results[0].keys()
    tmp = path + ".tmp.npz"
    np.savez(tmp, **{k: np.array([r[k] for r in results]) for k in keys})
    os.replace(tmp, path)


def worker(w, args, settings):
    import torch
    torch.set_num_threads(args.threads)
    from sbi.utils import BoxUniform
    inp = dict(np.load(args.inputs, allow_pickle=False))
    prior = BoxUniform(low=torch.tensor(inp["prior_low"], dtype=torch.float32),
                       high=torch.tensor(inp["prior_high"], dtype=torch.float32))
    name = str(inp["dataset_safe"])
    path = os.path.join(args.out_dir, f"{name}_worker{w}{'_TEST' if args.test else ''}.npz")
    results = []
    if os.path.exists(path):                                 # carry on from an earlier job
        old = np.load(path)
        results = [{k: old[k][i] for k in old.files} for i in range(len(old["b"]))]
    done = {int(r["b"]) for r in results}
    for b in range(w, args.n_boot, args.workers):
        if b in done:
            continue
        t0 = time.time()
        r = one_repeat(b, inp, settings, prior)
        results.append(r)
        save(path, results)
        print(f"worker {w}: repeat {b} done in {time.time() - t0:.0f} s  ({r['n_unique']} different runs, "
              f"{r['n_oob']} out-of-bag; epochs NPE {r['npe_epochs']}, NRE {r['nre_epochs']}; NRE ESS {r['nre_ess']:.0f})",
              flush=True)
    print(f"worker {w}: finished, {len(results)} repeats in {path}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--n-boot", type=int, default=100)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--threads", type=int, default=4, help="torch threads per worker")
    p.add_argument("--test", action="store_true", help="tiny settings and 1 repeat, to check the code runs")
    args = p.parse_args()

    inp = np.load(args.inputs, allow_pickle=False)
    settings = json.loads(str(inp["settings"]))
    if args.test:
        settings.update(n_aug=5, max_epochs=1, n_prior=20_000, n_samples=500)
        args.n_boot, args.workers = 1, 1
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"dataset {inp['dataset']}: pool of {len(inp['pool_idx'])} runs, {args.n_boot} repeats, "
          f"{args.workers} workers x {args.threads} threads; settings {settings}", flush=True)

    if args.workers == 1:
        worker(0, args, settings)
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=worker, args=(w, args, settings)) for w in range(args.workers)]
        for pr in procs:
            pr.start()
        for pr in procs:
            pr.join()
        bad = [w for w, pr in enumerate(procs) if pr.exitcode != 0]
        if bad:
            raise SystemExit(f"workers {bad} failed: see the error file")


if __name__ == "__main__":
    main()
