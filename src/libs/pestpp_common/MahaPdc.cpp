#include <algorithm>
#include <numeric>
#include <limits>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include "MahaPdc.h"

using namespace std;


//copy the listed columns of m
static Eigen::MatrixXd maha_cols(const Eigen::MatrixXd& m, const vector<int>& idx)
{
	Eigen::MatrixXd s(m.rows(), idx.size());
	for (int i = 0; i < idx.size(); i++)
		s.col(i) = m.col(idx[i]);
	return s;
}


//copy the listed entries of v
static Eigen::VectorXd maha_elems(const Eigen::VectorXd& v, const vector<int>& idx)
{
	Eigen::VectorXd s(idx.size());
	for (int i = 0; i < idx.size(); i++)
		s[i] = v[idx[i]];
	return s;
}


//the cutoff the data's smallest distance is held against
static double maha_cutoff(const Eigen::VectorXd& ref_min_d2, double sigma_dist)
{
	if (sigma_dist <= 0.0)
		return ref_min_d2.maxCoeff();
	double mn = ref_min_d2.mean();
	double sd = sqrt((ref_min_d2.array() - mn).square().sum() / double(ref_min_d2.size() - 1));
	return mn + (sigma_dist * sd);
}


//C = S S^T / dof + R for one group, factored the cheaper way: through the N x N
//woodbury system when the group has more obs than realizations, otherwise as the
//group's own n x n matrix.  either way the results are the same up to round off.
//S is n x N, centered
class MahaFactor
{
public:
	MahaFactor(const Eigen::MatrixXd& S, const Eigen::VectorXd& noise_var, double dof)
	{
		int n = (int)S.rows();
		int N = (int)S.cols();
		woodbury = n > N;
		rinv = noise_var.cwiseInverse();
		double sc = sqrt(dof);
		if (woodbury)
		{
			//C^-1 = R^-1 - U (I + D^T R^-1 D)^-1 U^T, D = S/sqrt(dof), U = R^-1 D
			U = (rinv.asDiagonal() * S) / sc;
			Eigen::MatrixXd M = (S.transpose() * U) / sc;
			M.diagonal().array() += 1.0;
			fact.compute(M);
		}
		else
		{
			Eigen::MatrixXd C = (S * S.transpose()) / dof;
			C.diagonal() += noise_var;
			fact.compute(C);
		}
		if (fact.info() != Eigen::Success)
			throw runtime_error("MahaFactor error: failed to factor the group covariance");
	}

	//C^-1 A
	Eigen::MatrixXd apply(const Eigen::MatrixXd& A) const
	{
		if (woodbury)
			return (rinv.asDiagonal() * A) - (U * fact.solve(U.transpose() * A));
		return fact.solve(A);
	}

	//diagonal of C^-1
	Eigen::VectorXd inv_diag() const
	{
		if (woodbury)
		{
			Eigen::MatrixXd W = fact.solve(U.transpose());
			return rinv - U.cwiseProduct(W.transpose()).rowwise().sum();
		}
		int n = (int)rinv.size();
		return fact.solve(Eigen::MatrixXd::Identity(n, n)).diagonal();
	}

	bool woodbury;

private:
	Eigen::VectorXd rinv;
	Eigen::MatrixXd U;
	Eigen::LDLT<Eigen::MatrixXd> fact;
};


void maha_group_distances(const Eigen::MatrixXd& sim, const Eigen::MatrixXd& noisy,
	const Eigen::VectorXd& obsval, const Eigen::VectorXd& noise_var,
	Eigen::VectorXd& data_d2, Eigen::VectorXd& ref_min_d2, Eigen::VectorXd& z,
	bool do_ref, bool do_z, const Eigen::MatrixXd* pseudo_noise)
{
	int N = (int)sim.rows();
	int n = (int)sim.cols();
	if ((noisy.rows() != N) || (noisy.cols() != n) || (obsval.size() != n) || (noise_var.size() != n))
		throw runtime_error("maha_group_distances() error: sim, noisy, obsval and noise_var sizes disagree");
	if (n == 0)
		throw runtime_error("maha_group_distances() error: no obs");
	if (N < 3)
		throw runtime_error("maha_group_distances() error: need at least 3 realizations");
	for (int i = 0; i < n; i++)
		if (!(noise_var[i] > 0.0))
			throw runtime_error("maha_group_distances() error: noise variance must be positive");
	if ((pseudo_noise != nullptr) && ((pseudo_noise->rows() != N) || (pseudo_noise->cols() != n)))
		throw runtime_error("maha_group_distances() error: pseudo_noise size disagrees with sim");

	//column form: obs down the rows, realizations across.  everything is centered on the
	//sim mean so the all-pairs products below work on deviation-sized numbers
	Eigen::MatrixXd S = sim.transpose();
	Eigen::VectorXd sbar = S.rowwise().mean();
	S.colwise() -= sbar;
	//the noise realization j carries is e_j = d_j - obsval, so the data residual
	//d_j - s_j = obsval - (s_j - e_j).  Y holds (s_j - e_j), centered.  the observed
	//value itself carries a measurement error too, so pseudo-data k gets one of its
	//own: P holds (s_k + e_k), centered
	Eigen::MatrixXd E = noisy.transpose();
	E.colwise() -= obsval;
	Eigen::MatrixXd Y = S - E;
	Eigen::VectorXd d = obsval - sbar;

	//data distances against the whole ensemble: C = S S^T / (N-1) + R
	MahaFactor cf(S, noise_var, double(N - 1));
	Eigen::MatrixXd res = (-Y).colwise() + d;
	Eigen::MatrixXd cres = cf.apply(res);
	data_d2 = res.cwiseProduct(cres).colwise().sum().transpose();

	if (do_z)
	{
		//leave-one-out z at the realization nearest the data:
		//z_i = (C^-1 r)_i / sqrt((C^-1)_ii)
		int jn = 0;
		data_d2.minCoeff(&jn);
		Eigen::VectorXd cdiag = cf.inv_diag();
		for (int i = 0; i < n; i++)
			if (!(cdiag[i] > 0.0))
				throw runtime_error("maha_group_distances() error: non-positive diagonal of the inverse");
		z = cres.col(jn).array() / cdiag.array().sqrt();
	}

	if (do_ref)
	{
		//pseudo-data k against realization j: residual (s_k + e_k) - (s_j - e_j), with
		//realization k left out of the covariance.  with A = S S^T, leaving k out gives
		//C_-k = A/(N-2) - g c_k c_k^T, g = N/((N-1)(N-2)), c_k the centered column k.
		//so factor B = A/(N-2) + R once and take each k as a sherman-morrison downdate:
		//q_-k(r) = q_B(r) + g (c_k^T B^-1 r)^2 / (1 - g c_k^T B^-1 c_k)
		Eigen::MatrixXd P = S + E;
		if (pseudo_noise != nullptr)
			P = S + pseudo_noise->transpose();
		MahaFactor bf(S, noise_var, double(N - 2));
		Eigen::MatrixXd BS = bf.apply(S);
		Eigen::MatrixXd BY = bf.apply(Y);
		Eigen::MatrixXd BP = bf.apply(P);
		Eigen::VectorXd qS = S.cwiseProduct(BS).colwise().sum().transpose();
		Eigen::VectorXd qY = Y.cwiseProduct(BY).colwise().sum().transpose();
		Eigen::VectorXd qP = P.cwiseProduct(BP).colwise().sum().transpose();
		Eigen::VectorXd hS = S.cwiseProduct(BP).colwise().sum().transpose();
		Eigen::MatrixXd GP = P.transpose() * BY;
		Eigen::MatrixXd GS = S.transpose() * BY;
		double g = double(N) / (double(N - 1) * double(N - 2));
		ref_min_d2.resize(N);
		double den, q, w, d2, mn;
		for (int k = 0; k < N; k++)
		{
			den = 1.0 - (g * qS[k]);
			if (!(den > 0.0))
				throw runtime_error("maha_group_distances() error: leave-one-out downdate is not positive definite");
			mn = numeric_limits<double>::max();
			for (int j = 0; j < N; j++)
			{
				if (j == k)
					continue;
				q = qP[k] + qY[j] - (2.0 * GP(k, j));
				w = hS[k] - GS(k, j);
				d2 = q + (g * w * w / den);
				if (d2 < mn)
					mn = d2;
			}
			ref_min_d2[k] = mn;
		}
	}
}


MahaGroupResult maha_group_pdc(const Eigen::MatrixXd& sim, const Eigen::MatrixXd& noisy,
	const Eigen::VectorXd& obsval, const Eigen::VectorXd& noise_var, double sigma_dist,
	int min_reals, const Eigen::MatrixXd* pseudo_noise)
{
	MahaGroupResult r;
	r.nobs = (int)sim.cols();
	r.nreals = (int)sim.rows();
	if (r.nobs == 0)
	{
		r.skipped = true;
		r.skip_reason = "no equality non-zero weighted obs";
		return r;
	}
	if (r.nreals < max(min_reals, 3))
	{
		r.skipped = true;
		r.skip_reason = "too few realizations";
		return r;
	}
	Eigen::VectorXd z;
	maha_group_distances(sim, noisy, obsval, noise_var, r.data_d2, r.ref_min_d2, z, true, false, pseudo_noise);
	r.data_min_d2 = r.data_d2.minCoeff(&r.nearest_real);
	r.data_mean_d2 = r.data_d2.mean();
	r.ref_mean = r.ref_min_d2.mean();
	r.ref_std = sqrt((r.ref_min_d2.array() - r.ref_mean).square().sum() / double(r.nreals - 1));
	r.ref_max = r.ref_min_d2.maxCoeff();
	r.cutoff = maha_cutoff(r.ref_min_d2, sigma_dist);
	r.flagged = r.data_min_d2 > r.cutoff;
	if (!r.flagged)
		return r;

	//greedy removal: largest |z| first, doubling the number taken per step
	vector<int> active(r.nobs);
	iota(active.begin(), active.end(), 0);
	Eigen::VectorXd dd, rr;
	maha_group_distances(sim, noisy, obsval, noise_var, dd, rr, z, false, true, pseudo_noise);
	bool cur_flag = true;
	int step = 0;
	while (true)
	{
		int nrem = max(1, (int)r.conflict_idx.size());
		nrem = min(nrem, (int)active.size());
		vector<int> order(active.size());
		iota(order.begin(), order.end(), 0);
		partial_sort(order.begin(), order.begin() + nrem, order.end(),
			[&z](int a, int b) { return abs(z[a]) > abs(z[b]); });
		vector<bool> take(active.size(), false);
		for (int i = 0; i < nrem; i++)
		{
			take[order[i]] = true;
			r.conflict_idx.push_back(active[order[i]]);
			r.conflict_z.push_back(z[order[i]]);
			r.conflict_step.push_back(step);
		}
		vector<int> keep;
		for (int i = 0; i < active.size(); i++)
			if (!take[i])
				keep.push_back(active[i]);
		active = keep;
		step++;
		if (active.size() == 0)
		{
			cur_flag = false;
			break;
		}
		Eigen::MatrixXd pn;
		if (pseudo_noise != nullptr)
			pn = maha_cols(*pseudo_noise, active);
		maha_group_distances(maha_cols(sim, active), maha_cols(noisy, active), maha_elems(obsval, active),
			maha_elems(noise_var, active), dd, rr, z, true, true, (pseudo_noise != nullptr) ? &pn : nullptr);
		cur_flag = dd.minCoeff() > maha_cutoff(rr, sigma_dist);
		if (!cur_flag)
			break;
	}
	r.resolved = !cur_flag;
	return r;
}


vector<MahaGroupResult> maha_pdc_by_group(const Eigen::MatrixXd& sim, const Eigen::MatrixXd& noisy,
	const Eigen::VectorXd& obsval, const Eigen::VectorXd& noise_var,
	const vector<string>& group_names, const vector<vector<int>>& group_idxs,
	double sigma_dist, int min_reals, const Eigen::MatrixXd* pseudo_noise)
{
	int ng = (int)group_names.size();
	if (group_idxs.size() != ng)
		throw runtime_error("maha_pdc_by_group() error: group_names and group_idxs sizes disagree");
	if ((noisy.rows() != sim.rows()) || (noisy.cols() != sim.cols()) || (obsval.size() != sim.cols()) || (noise_var.size() != sim.cols()))
		throw runtime_error("maha_pdc_by_group() error: sim, noisy, obsval and noise_var sizes disagree");
	if ((pseudo_noise != nullptr) && ((pseudo_noise->rows() != sim.rows()) || (pseudo_noise->cols() != sim.cols())))
		throw runtime_error("maha_pdc_by_group() error: pseudo_noise size disagrees with sim");
	vector<MahaGroupResult> results;
	Eigen::MatrixXd pn;
	for (int ig = 0; ig < ng; ig++)
	{
		const vector<int>& idx = group_idxs[ig];
		if (pseudo_noise != nullptr)
			pn = maha_cols(*pseudo_noise, idx);
		MahaGroupResult r = maha_group_pdc(maha_cols(sim, idx), maha_cols(noisy, idx), maha_elems(obsval, idx),
			maha_elems(noise_var, idx), sigma_dist, min_reals, (pseudo_noise != nullptr) ? &pn : nullptr);
		r.group = group_names[ig];
		results.push_back(r);
	}
	return results;
}
