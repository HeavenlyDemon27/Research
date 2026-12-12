
# Camera Geometry

## 1. World Coordinate System

A world coordinate system is a fixed 3D reference
frame used to describe the positions of objects
within an environment.

It uses three axes (X, Y, Z), with a common
origin (0, 0, 0).

All objects in the scene can be represented
relative to this reference frame.

## 2. Camera Coordinate System

A camera coordinate system is a 3D reference
frame associated with a camera.

Its origin is generally located at the camera's
optical center.

Its axes describe directions relative to the
camera's orientation.

Unlike the world coordinate system, it moves
and rotates with the camera.

## 3. Why Both Coordinate Systems Are Required

The world coordinate system provides a common
reference for the entire 3D scene.

The camera coordinate system describes the
position of objects relative to an individual
camera.

When multiple photographs are captured from
different viewpoints, camera coordinate systems
allow us to describe each camera's observation
of the same world.

Coordinate transformations connect the two.

## 4. Relevance to NeRF

NeRF uses multiple images captured from different
camera positions and orientations.

Camera information helps generate rays
corresponding to image pixels.

These rays are used to sample 3D positions
within the scene, which the NeRF network
uses to predict density and color.

## 5. Concepts to Study Next

- Camera pose
- Rotation and translation
- Coordinate transformations
- Camera intrinsics
- Camera extrinsics
- Camera ray generation

## 6. References

- Nerfstudio: Camera Models
  https://docs.nerf.studio/nerfology/model_components/visualize_cameras.html


## 7. Camera Geometry Learning Checklist

- [x] World coordinate system
- [x] Camera coordinate system
- [ ] Camera pose
- [ ] Rotation and translation
- [ ] Coordinate transformations
- [ ] Camera intrinsics
- [ ] Camera extrinsics
- [ ] Camera ray generation

