// Exercises the shipped vertex-displacement measurement against real three.js
// skinning: real bones, real weight attributes, real getVertexPosition math.
import * as THREE from 'three';
import {measureVertexDisplacement, sampledIndices} from './book_3d_measure.mjs';

function skinnedActor({weighted = true} = {}) {
  const geometry = new THREE.BufferGeometry();
  const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0]);
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  // Every vertex is fully weighted to bone 1, which is the bone that moves.
  geometry.setAttribute(
    'skinIndex',
    new THREE.Uint16BufferAttribute(new Uint16Array(16).fill(1), 4),
  );
  const weights = new Float32Array(16);
  for (let i = 0; i < 16; i += 4) weights[i] = weighted ? 1 : 0;
  geometry.setAttribute('skinWeight', new THREE.Float32BufferAttribute(weights, 4));
  const root = new THREE.Bone();
  const child = new THREE.Bone();
  root.add(child);
  root.position.set(0, 0, 0);
  const skeleton = new THREE.Skeleton([root, child]);
  const mesh = new THREE.SkinnedMesh(geometry, new THREE.MeshBasicMaterial());
  mesh.add(root);
  mesh.bind(skeleton);
  return {mesh, child};
}

const results = {};

{
  const {mesh, child} = skinnedActor();
  results.genuine = measureVertexDisplacement(mesh, [
    () => child.position.set(0, 0, 0),
    () => child.position.set(0, 0.5, 0),
  ]);
}

{
  const {mesh, child} = skinnedActor();
  results.static = measureVertexDisplacement(mesh, [
    () => child.position.set(0, 0, 0),
    () => child.position.set(0, 0, 0),
  ]);
}

{
  // The reviewer's case: the bone moves, but no vertex is weighted to it.
  const {mesh, child} = skinnedActor({weighted: false});
  results.unweighted = measureVertexDisplacement(mesh, [
    () => child.position.set(0, 0, 0),
    () => child.position.set(0, 0.5, 0),
  ]);
}

results.sampled = sampledIndices(1000).length;

process.stdout.write(JSON.stringify(results));
