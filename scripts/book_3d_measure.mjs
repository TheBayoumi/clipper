// FP-51: real body animation is measured deformation of the skinned mesh.
//
// Bones moving is not evidence that the rendered body moves: an unweighted bone
// can swing while every vertex stays where it was. This walks a deterministic
// subset of the mesh's vertices and asks three.js for their skinned positions at
// two poses, so the number that reaches the manifest is a displacement of
// geometry, not a displacement of a skeleton.

import {Vector3} from 'three';

const MAX_SAMPLED_VERTICES = 256;

export function sampledIndices(vertexCount) {
  if (!Number.isFinite(vertexCount) || vertexCount <= 0) return [];
  const step = Math.max(1, Math.floor(vertexCount / MAX_SAMPLED_VERTICES));
  const indices = [];
  for (let i = 0; i < vertexCount; i += step) indices.push(i);
  return indices;
}

function skinnedPoints(mesh, indices) {
  // Bone world matrices are what the skinning math reads, so they have to be
  // brought up to date before a pose is sampled.
  mesh.updateMatrixWorld(true);
  mesh.skeleton.update();
  return indices.map((index) => mesh.getVertexPosition(index, new Vector3()).clone());
}

export function measureVertexDisplacement(mesh, poses) {
  if (!mesh || mesh.isSkinnedMesh !== true || !mesh.geometry || !mesh.skeleton) return 0;
  const position = mesh.geometry.getAttribute('position');
  if (!position) return 0;
  const indices = sampledIndices(position.count);
  if (!indices.length || poses.length < 2) return 0;
  const [first, second] = poses.map((pose) => {
    pose();
    return skinnedPoints(mesh, indices);
  });
  let largest = 0;
  for (let i = 0; i < first.length; i += 1) {
    largest = Math.max(largest, first[i].distanceTo(second[i]));
  }
  return largest;
}
