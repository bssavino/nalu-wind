// Copyright 2019 National Technology & Engineering Solutions of Sandia, LLC
// (NTESS), National Renewable Energy Laboratory, University of Texas Austin,
// Northwest Research Associates. Under the terms of Contract DE-NA0003525
// with NTESS, the U.S. Government retains certain rights in this software.
//
// This software is released under the BSD 3-clause license. See LICENSE file
// for more details.

#include "node_kernels/TKESSTIDDESBLTM2015NodeKernel.h"
#include "Realm.h"
#include "SolutionOptions.h"
#include "utils/StkHelpers.h"
#include "SimdInterface.h"

#include "stk_mesh/base/MetaData.hpp"
//#include "stk_mesh/base/Types.hpp" 

namespace sierra {
namespace nalu {

TKESSTIDDESBLTM2015NodeKernel::TKESSTIDDESBLTM2015NodeKernel(
  const stk::mesh::MetaData& meta)
  : NGPNodeKernel<TKESSTIDDESBLTM2015NodeKernel>(),
    tkeID_(get_field_ordinal(meta, "turbulent_ke")),
    sdrID_(get_field_ordinal(meta, "specific_dissipation_rate")),
    densityID_(get_field_ordinal(meta, "density")),
    viscID_(get_field_ordinal(meta, "viscosity")),
    tviscID_(get_field_ordinal(meta, "turbulent_viscosity")),
    dudxID_(get_field_ordinal(meta, "dudx")),
    wallDistID_(get_field_ordinal(meta, "minimum_distance_to_wall")),
    dualNodalVolumeID_(get_field_ordinal(meta, "dual_nodal_volume")),
    maxLenScaleID_(get_field_ordinal(meta, "sst_max_length_scale")),
    fOneBlendID_(get_field_ordinal(meta, "sst_f_one_blending")),
    ransIndicatorID_(get_field_ordinal(meta, "iddes_rans_indicator")),
    gamintID_(get_field_ordinal(meta, "gamma_transition")),
    iddesModeID_(get_field_ordinal(meta, "iddes_mode")),
    dwalldistdxID_(get_field_ordinal(meta, "dwalldistdx")),
    dnDotVdxID_(get_field_ordinal(meta, "dnDotVdx")),
    velocityID_(get_field_ordinal(meta, "velocity")),
    nDim_(meta.spatial_dimension())
{
}

void
TKESSTIDDESBLTM2015NodeKernel::setup(Realm& realm)
{
  const auto& fieldMgr = realm.ngp_field_manager();

  tke_ = fieldMgr.get_field<double>(tkeID_);
  sdr_ = fieldMgr.get_field<double>(sdrID_);
  density_ = fieldMgr.get_field<double>(densityID_);
  tvisc_ = fieldMgr.get_field<double>(tviscID_);
  dudx_ = fieldMgr.get_field<double>(dudxID_);
  dualNodalVolume_ = fieldMgr.get_field<double>(dualNodalVolumeID_);
  gamint_ = fieldMgr.get_field<double>(gamintID_);
  visc_ = fieldMgr.get_field<double>(viscID_);
  wallDist_ = fieldMgr.get_field<double>(wallDistID_);
  
  maxLenScale_ = fieldMgr.get_field<double>(maxLenScaleID_);
  fOneBlend_ = fieldMgr.get_field<double>(fOneBlendID_);
  ransIndicator_ = fieldMgr.get_field<double>(ransIndicatorID_);

  iddesMode_ = fieldMgr.get_field<double>(iddesModeID_);

  // For lamda0L calculation
  dwalldistdx_ = fieldMgr.get_field<double>(dwalldistdxID_);
  dnDotVdx_ = fieldMgr.get_field<double>(dnDotVdxID_);
  velocity_ = fieldMgr.get_field<double>(velocityID_);

  // Update turbulence model constants
  betaStar_ = realm.get_turb_model_constant(TM_betaStar);
  tkeProdLimitRatio_ = realm.get_turb_model_constant(TM_tkeProdLimitRatio);
  tkeAmb_ = realm.get_turb_model_constant(TM_tkeAmb);
  sdrAmb_ = realm.get_turb_model_constant(TM_sdrAmb);

  // this is the cdes2 from the Gritskavich 2012 paper
  cDESke_ = realm.get_turb_model_constant(TM_cDESke);
  // this is the cdes1 from the Gritskavich 2012 paper
  cDESkw_ = realm.get_turb_model_constant(TM_cDESkw);
  kappa_ = realm.get_turb_model_constant(TM_kappa);
  iddes_Cw_ = realm.get_turb_model_constant(TM_iddes_Cw);
  iddes_Cdt1_ = realm.get_turb_model_constant(TM_iddes_Cdt1);
  iddes_Cdt2_ = realm.get_turb_model_constant(TM_iddes_Cdt2);
  iddes_Cl_ = realm.get_turb_model_constant(TM_iddes_Cl);
  iddes_Ct_ = realm.get_turb_model_constant(TM_iddes_Ct);

  sThres_ = realm.get_turb_model_constant(TM_sThres);
  
  
}

KOKKOS_FUNCTION
void
TKESSTIDDESBLTM2015NodeKernel::execute(
  NodeKernelTraits::LhsType& lhs,
  NodeKernelTraits::RhsType& rhs,
  const stk::mesh::FastMeshIndex& node)
{
  using DblType = NodeKernelTraits::DblType;

  const DblType tke = tke_.get(node, 0);
  const DblType sdr = sdr_.get(node, 0);
  const DblType density = density_.get(node, 0);
  const DblType tvisc = tvisc_.get(node, 0);
  const DblType dVol = dualNodalVolume_.get(node, 0);

  const DblType gamint = gamint_.get(node, 0);
  const DblType visc = visc_.get(node, 0);
  const DblType dw = wallDist_.get(node, 0);

  const DblType maxLenScale = maxLenScale_.get(node, 0);
  const DblType fOneBlend = fOneBlend_.get(node, 0);

    
  const DblType Ck_BLT = 1.0;
  const DblType CSEP = 1.0;
  const DblType Retclim = 1100.0;

  DblType sijSq = 1.0e-16;
  DblType omegaSq = 1.0e-16;

  DblType sijMag = 1.0e-16;
  DblType vortMag = 1.0e-16;

  for (int i = 0; i < nDim_; ++i) {
    for (int j = 0; j < nDim_; ++j) {
      const double duidxj = dudx_.get(node, nDim_ * i + j);
      const double dujdxi = dudx_.get(node, nDim_ * j + i);

      const double rateOfStrain = 0.5 * (duidxj + dujdxi);
      const double vortTensor = 0.5 * (duidxj - dujdxi);

      sijMag += rateOfStrain * rateOfStrain;
      vortMag += vortTensor * vortTensor;

      sijSq += rateOfStrain * rateOfStrain;
      omegaSq += vortTensor * vortTensor;

    }
  }
  sijSq *= 2.0;
  omegaSq *= 2.0;

  sijMag = stk::math::sqrt(2.0 * sijMag);
  vortMag = stk::math::sqrt(2.0 * vortMag);

  const DblType Rev = density * dw * dw * sijMag / visc;
  const DblType Fonlim =
    stk::math::min(stk::math::max(Rev / 2.2 / Retclim - 1.0, 0.0), 3.0);
  
    // Pk based on Kato-Launder formulation
  const DblType Pk = gamint * tvisc * sijMag * vortMag;
  const DblType Pklim =
    5.0 * Ck_BLT * stk::math::max(gamint - 0.2, 0.0) * (1.0 - gamint) * Fonlim *
    stk::math::max(3.0 * CSEP * visc - tvisc, 0.0) * sijMag * vortMag;

  // ======= length scale calculation =======
  
  DblType denom =
    density * kappa_ * kappa_ * dw * dw *
    stk::math::max(stk::math::sqrt(0.5 * (sijSq + omegaSq)), 1e-10);
  DblType rdl = visc / denom;
  DblType rdt = tvisc / denom;
  DblType fl = stk::math::tanh(stk::math::pow(iddes_Cl_ * iddes_Cl_ * rdl, 10));
  DblType ft = stk::math::tanh(stk::math::pow(iddes_Ct_ * iddes_Ct_ * rdt, 3));
  DblType alpha = 0.25 - dw / maxLenScale;
  DblType fe1 = (alpha < 0) ? 2.0 * stk::math::exp(-9.0 * alpha * alpha)
                            : 2.0 * stk::math::exp(-11.09 * alpha * alpha);
  DblType fe2 = 1.0 - stk::math::max(ft, fl);
  DblType fe = fe2 * stk::math::max((fe1 - 1.0), 0.0);
  DblType fb = stk::math::min(2.0 * stk::math::exp(-9.0 * alpha * alpha), 1.0);
  DblType fdt =
    1.0 - stk::math::tanh(stk::math::pow(iddes_Cdt1_ * rdt, iddes_Cdt2_));
  DblType fdHat = stk::math::max((1.0 - fdt), fb);
  DblType delta =
    stk::math::min(iddes_Cw_ * stk::math::max(dw, maxLenScale), maxLenScale);

  
  // blend cDES constant
  const DblType cDES = fOneBlend * cDESkw_ + (1.0 - fOneBlend) * cDESke_;
  
  const DblType sqrtTke = stk::math::sqrt(tke);
  const DblType lSST = sqrtTke / betaStar_ / sdr;
  const DblType lLES = cDES * delta;

  // ======== APG SENSOR CALCULATION =========
  DblType dvnn = 0.0;
  for (int i = 0; i < nDim_; ++i) {
      dvnn += dwalldistdx_.get(node, i) * dnDotVdx_.get(node, i);
  } 
  DblType lamda0L = 0.0;
  lamda0L = -7.57e-3 * dvnn * dw * dw * density / visc + 0.0128;
  lamda0L = stk::math::min(stk::math::max(lamda0L, -1.0), 1.0);

  // Compute wall-normal velocity magnitude: nDotV
  DblType nDotV = 0.0;
  for (int i = 0; i < nDim_; ++i) {
    nDotV += dwalldistdx_.get(node,i)*velocity_.get(node,i);
  }
  // Compute wall-parallel velocity
  double u_par_vec[3];
  for (int i = 0; i < nDim_; ++i) {
    u_par_vec[i] = velocity_.get(node, i) - nDotV*dwalldistdx_.get(node, i);
  }
  // Compute magnitude of wall-parallel velocity: u_par_mag = mag(u_par_vec)
  DblType u_par_mag = 0.0;
  for (int i = 0; i < nDim_; ++i) {
    u_par_mag += u_par_vec[i] * u_par_vec[i];
  }
  u_par_mag = stk::math::sqrt(u_par_mag);
  // Compute Re_theta wiht menter approximation theta=d_w at the center of the boundary layer
  const DblType Re = u_par_mag * dw * density / visc;
  const DblType Gamma = sThres_;

  // Calculate laminar and turbuletn criteria
  const DblType lamda0L_lam = -0.0681;
  const DblType lamda0L_turb = Gamma * stk::math::pow(Re, 0.75);
  const DblType lamda0L_thres = (1-gamint)*lamda0L_lam + gamint*lamda0L_turb;
  // ========= END APG SENSOR CALCULATION ===========
  
  // set fe=0 if in apg region
  if (lamda0L<lamda0L_thres) {
    fe = 0.0;
  }

  const DblType ransInd = fdHat * (1.0 + fe);

  ransIndicator_.get(node, 0) = ransInd;
  iddesMode_.get(node, 0) = fdHat;

  // Find minimum length scale, limit minimum value to 1.0e-16 to prevent
  // division by zero later on
  const DblType lIDDES =
    stk::math::max(1.0e-16, ransInd * lSST + (1.0 - fdHat) * lLES);

  // ======= end length scale calculation =======

  // Destruction terms, divide by length scale, only change in Gristkavich 2012 =====
  DblType Dk = 1.0*density * tke * sqrtTke / lIDDES;

  
  // SUST source term
  const DblType sqrtTkeAmb = stk::math::sqrt(tkeAmb_);
  const DblType lSSTAmb =
    sqrtTkeAmb / betaStar_ / stk::math::max(1.0e-16, sdrAmb_);
  const DblType lIDDESAmb =
   stk::math::max(1.0e-16, ransInd * lSSTAmb + (1.0 - fdHat) * lLES);
  const DblType Dkamb = density * tkeAmb_ * sqrtTkeAmb / lIDDESAmb;

  rhs(0) += (Pk + Pklim - stk::math::max(gamint, 0.1) * Dk + Dkamb) * dVol;
  lhs(0, 0) +=
    1.5 * density / lIDDES * sqrtTke * stk::math::max(gamint, 0.1) * dVol; //test at 1.0
}

} // namespace nalu
} // namespace sierra

// ====== VERSION BELOW MATCHES RANS RESULTS =====
// Copyright 2017 National Technology & Engineering Solutions of Sandia, LLC
// (NTESS), National Renewable Energy Laboratory, University of Texas Austin,
// Northwest Research Associates. Under the terms of Contract DE-NA0003525
// with NTESS, the U.S. Government retains certain rights in this software.
//
// This software is released under the BSD 3-clause license. See LICENSE file
// for more details.
//
/*
#include "node_kernels/TKESSTIDDESBLTM2015NodeKernel.h"
#include "Realm.h"
#include "SolutionOptions.h"
#include "SimdInterface.h"
#include "utils/StkHelpers.h"

#include "stk_mesh/base/MetaData.hpp"
#include "stk_mesh/base/Types.hpp"
#include <Kokkos_Core.hpp>

namespace sierra {
namespace nalu {

TKESSTIDDESBLTM2015NodeKernel::TKESSTIDDESBLTM2015NodeKernel(
  const stk::mesh::MetaData& meta)
  : NGPNodeKernel<TKESSTIDDESBLTM2015NodeKernel>(),
    tkeID_(get_field_ordinal(meta, "turbulent_ke")),
    sdrID_(get_field_ordinal(meta, "specific_dissipation_rate")),
    densityID_(get_field_ordinal(meta, "density")),
    viscID_(get_field_ordinal(meta, "viscosity")),
    tviscID_(get_field_ordinal(meta, "turbulent_viscosity")),
    dudxID_(get_field_ordinal(meta, "dudx")),
    wallDistID_(get_field_ordinal(meta, "minimum_distance_to_wall")),
    dualNodalVolumeID_(get_field_ordinal(meta, "dual_nodal_volume")),
    gamintID_(get_field_ordinal(meta, "gamma_transition")),
    nDim_(meta.spatial_dimension())
{
}

void
TKESSTIDDESBLTM2015NodeKernel::setup(Realm& realm)
{
  const auto& fieldMgr = realm.ngp_field_manager();

  tke_ = fieldMgr.get_field<double>(tkeID_);
  sdr_ = fieldMgr.get_field<double>(sdrID_);
  density_ = fieldMgr.get_field<double>(densityID_);
  tvisc_ = fieldMgr.get_field<double>(tviscID_);
  dudx_ = fieldMgr.get_field<double>(dudxID_);
  dualNodalVolume_ = fieldMgr.get_field<double>(dualNodalVolumeID_);
  gamint_ = fieldMgr.get_field<double>(gamintID_);
  visc_ = fieldMgr.get_field<double>(viscID_);
  wallDist_ = fieldMgr.get_field<double>(wallDistID_);

  // Update turbulence model constants
  betaStar_ = realm.get_turb_model_constant(TM_betaStar);
  tkeProdLimitRatio_ = realm.get_turb_model_constant(TM_tkeProdLimitRatio);
  tkeAmb_ = realm.get_turb_model_constant(TM_tkeAmb);
  sdrAmb_ = realm.get_turb_model_constant(TM_sdrAmb);
}

KOKKOS_FUNCTION
void
TKESSTIDDESBLTM2015NodeKernel::execute(
  NodeKernelTraits::LhsType& lhs,
  NodeKernelTraits::RhsType& rhs,
  const stk::mesh::FastMeshIndex& node)
{
  using DblType = NodeKernelTraits::DblType;

  // See https://turbmodels.larc.nasa.gov/sst.html for details

  const DblType tke = tke_.get(node, 0);
  const DblType sdr = sdr_.get(node, 0);
  const DblType density = density_.get(node, 0);
  const DblType tvisc = tvisc_.get(node, 0);
  const DblType dVol = dualNodalVolume_.get(node, 0);

  const DblType gamint = gamint_.get(node, 0);
  const DblType visc = visc_.get(node, 0);
  const DblType dw = wallDist_.get(node, 0);

  const DblType Ck_BLT = 1.0;
  const DblType CSEP = 1.0;
  const DblType Retclim = 1100.0;

  DblType sijMag = 1.0e-16;
  DblType vortMag = 1.0e-16;

  for (int i = 0; i < nDim_; ++i) {
    for (int j = 0; j < nDim_; ++j) {
      const double duidxj = dudx_.get(node, nDim_ * i + j);
      const double dujdxi = dudx_.get(node, nDim_ * j + i);

      const double rateOfStrain = 0.5 * (duidxj + dujdxi);
      const double vortTensor = 0.5 * (duidxj - dujdxi);

      sijMag += rateOfStrain * rateOfStrain;
      vortMag += vortTensor * vortTensor;
    }
  }

  sijMag = stk::math::sqrt(2.0 * sijMag);
  vortMag = stk::math::sqrt(2.0 * vortMag);

  const DblType Rev = density * dw * dw * sijMag / visc;
  const DblType Fonlim =
    stk::math::min(stk::math::max(Rev / 2.2 / Retclim - 1.0, 0.0), 3.0);

  // Pk based on Kato-Launder formulation
  const DblType Pk = gamint * tvisc * sijMag * vortMag;
  const DblType Pklim =
    5.0 * Ck_BLT * stk::math::max(gamint - 0.2, 0.0) * (1.0 - gamint) * Fonlim *
    stk::math::max(3.0 * CSEP * visc - tvisc, 0.0) * sijMag * vortMag;
  const DblType Dk =
    betaStar_ * density * sdr * tke * stk::math::max(gamint, 0.1);

  // SUST source term
  const DblType Dkamb = betaStar_ * density * sdrAmb_ * tkeAmb_;

  rhs(0) += (Pk + Pklim - Dk + Dkamb) * dVol;
  lhs(0, 0) += betaStar_ * density * sdr * stk::math::max(gamint, 0.1) * dVol;
  
  //Kokkos::printf("The Correct TKE is called\n");
 

}

} // namespace nalu
} // namespace sierra
*/
