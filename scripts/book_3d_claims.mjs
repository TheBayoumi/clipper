// FP-51: the manifest may only claim what the render measured.
//
// The scene publishes its evidence after it has advanced the mixer, and the
// renderer records the decode it ran. These two facts are the whole basis for
// the manifest's motion and decode claims; nothing here may assert them from a
// constant.

export function deriveClaims(evidence, decode) {
  const measured = evidence && typeof evidence === 'object' ? evidence : {};
  const skinned = measured.skinning === true;
  // A bone moving is not a body moving: only measured vertex displacement
  // counts, so an unweighted bone cannot carry the claim.
  const displaced = Number(measured.vertexDisplacement) > 1e-4;
  const decoded = Boolean(decode) && decode.status === 0;
  const realBodyAnimation = skinned && displaced;
  return {
    fullDecode: decoded,
    realBodyAnimation,
    status: realBodyAnimation && decoded
      ? 'REAL_SKELETAL_MOTION_REVIEW_ONLY'
      : 'MEASUREMENT_INCOMPLETE_REVIEW_ONLY',
  };
}
