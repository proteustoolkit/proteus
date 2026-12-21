// Which spaces have the same geometry at every point of an element (simplices with the affine map): their kernels compute the Jacobian,
// its inverse and the basis gradients once per element and update only the basis values and the point's coordinates.
#pragma once
#include <type_traits>
#include "spaces.h"

namespace adrh
{
  template <class Space> struct IsAffineSpace : std::false_type {};
  template <int n> struct IsAffineSpace<P1Simplex<n>> : std::true_type {};
} // namespace adrh
