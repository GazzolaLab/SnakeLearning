import numpy as np
from elastica.interaction import *
from elastica.external_forces import NoForces

from numba import njit
from elastica.interaction import (
    elements_to_nodes_inplace,
    find_slipping_elements,
    node_to_element_position,
    node_to_element_velocity,
)
from elastica._linalg import (
    _batch_cross,
    _batch_norm,
    _batch_dot,
    _batch_product_k_ik_to_ik,
    _batch_product_i_k_to_ik,
)

import sys
sys.path.append("../ContinuumSnakeTerrainRL/")


# Anisotrpic Coulomb friction -- Kinetic friction ONLY. No static, No rolling!!
# Developed based on and validated against to D. HU and M Shelley PNAS 2009
# NOTE: friction coefficients are passed as arrays in the order
# mu_forward : mu_backward : mu_sideways
# NOTE: HERE, OVERALL FORCE IN OPPOSITE DERICTION IS REMOVED FROM 
# GROUND RESPONCE FORCE AND FRICTION, to make the model generic for interacting 
# with 3-D terrains and objects.

# THIS VERSION IMPLEMENTS HETEROGENEUOUS GROUND FRICTION, COMBINING ANISOTROPIC AND ISOTROPIC REGIONS
 
class HeterogeneousKineticCoulomb_3DTerrain_Interaction_Strip(NoForces, InteractionPlane):
    """
    This heterogeneous kinetic Coulomb friction plane class for building 3D terrains
    and objects. Rod interacts with this plane through only elastic and damping contacts.  

        Attributes
        ----------
        k: float
            Stiffness coefficient between the plane and the rod-like object.
        nu: float
            Dissipation coefficient between the plane and the rod-like object.
        plane_origin: numpy.ndarray
            2D (dim, 1) array containing data with 'float' type.
            Origin of the plane.
        plane_normal: numpy.ndarray
            2D (dim, 1) array containing data with 'float' type.
            The normal vector of the plane.
        slip_velocity_tol: float
            Velocity tolerance to determine if the element is slipping or not.
        kinetic_mu_array: numpy.ndarray
            1D (3,) array containing data with 'float' type.
            [forward, backward, sideways] kinetic friction coefficients.
    """

    def __init__(
        self,
        k,
        nu,
        plane_origin,
        plane_normal,
        slip_velocity_tol,
        kinetic_mu_array,
        kinetic_mu_sideways_pattern,
        pattern_center,
        pattern_radius,
        pattern_axis,
        **kwargs,
    ):
        """

        Parameters
        ----------
        k: float
            Stiffness coefficient between the plane and the rod-like object.
        nu: float
            Dissipation coefficient between the plane and the rod-like object.
        plane_origin: numpy.ndarray
            2D (dim, 1) array containing data with 'float' type.
            Origin of the plane.
        plane_normal: numpy.ndarray
            2D (dim, 1) array containing data with 'float' type.
            The normal vector of the plane.
        slip_velocity_tol: float
            Velocity tolerance to determine if the element is slipping or not.
        kinetic_mu_array: numpy.ndarray
            1D (3,) array containing data with 'float' type.
            [forward, backward, sideways] kinetic friction coefficients.
        list_of_grounds : list
            selection of ground types and obstacles.
        """
        InteractionPlane.__init__(self, k, nu, plane_origin, plane_normal)
        self.slip_velocity_tol = slip_velocity_tol
        (
            self.kinetic_mu_forward,
            self.kinetic_mu_backward,
            self.kinetic_mu_sideways,
        ) = kinetic_mu_array
        
        self.kinetic_mu_sideways_pattern = kinetic_mu_sideways_pattern
        self.pattern_center=pattern_center
        self.pattern_radius=pattern_radius
        self.pattern_axis=pattern_axis
        


    def apply_forces(self, system, time=0.0):
        """
        Call numba implementation to apply friction forces
        Parameters
        ----------
        system
        time

        Returns
        -------
        """
        #Apply all selected interaction modules --
        plane_interaction(
            self.plane_origin,
            self.plane_normal,
            self.surface_tol,
            self.slip_velocity_tol,
            self.k,
            self.nu,
            self.kinetic_mu_forward,
            self.kinetic_mu_backward,
            self.kinetic_mu_sideways,
            self.kinetic_mu_sideways_pattern,
            self.pattern_center,
            self.pattern_radius,
            self.pattern_axis,
            system.radius,
            system.mass,
            system.tangents,
            system.position_collection,
            system.director_collection,
            system.velocity_collection,
            system.omega_collection,
            system.internal_forces,
            system.external_forces,
            system.internal_torques,
            system.external_torques,
        )
        
# baseline interaction - plain ground
# called by rod routine - determine how rod interacts with the plane
@njit(cache=True)
def plane_interaction(
    plane_origin,
    plane_normal,
    surface_tol,
    slip_velocity_tol,
    k,
    nu,
    kinetic_mu_forward,
    kinetic_mu_backward,
    kinetic_mu_sideways,
    kinetic_mu_sideways_pattern,
    pattern_center,
    pattern_radius,
    pattern_axis,
    radius,
    mass,
    tangents,
    position_collection,
    director_collection,
    velocity_collection,
    omega_collection,
    internal_forces,
    external_forces,
    internal_torques,
    external_torques,
):
    
    n_elements = radius.shape[0]
    surface_normal = _batch_product_i_k_to_ik(plane_normal, np.ones(n_elements))
    # Compute element wise ground penetration
    element_position = node_to_element_position(position_collection)
    distance_from_plane = _batch_dot(surface_normal, (element_position - plane_origin)) 
    plane_penetration = np.minimum(distance_from_plane - radius, 0.0)
    
    # here sideway friction is an array, depending on if the snake is within the pattern,
    # each element is either kinetic_mu_sideways or kinetic_mu_sideways_pattern
    kinetic_mu_sideways_array = kinetic_mu_sideways * np.ones(n_elements) 
    # find out if snake is in any of the patterns
    for idx in range(len(pattern_axis)):
        pattern_center_idx = pattern_center[idx].reshape(3,1)
        vector_to_pattern_center = element_position - pattern_center_idx - distance_from_plane * surface_normal
        if pattern_axis[idx] == 0:
            distance_to_pattern = np.abs(vector_to_pattern_center[1])
        else:
            distance_to_pattern = np.abs(vector_to_pattern_center[0])    
        
        within_pattern_idx = np.where(distance_to_pattern < pattern_radius[idx])
        kinetic_mu_sideways_array[within_pattern_idx] = kinetic_mu_sideways_pattern

    plane_response_force_mag, no_contact_point_idx = apply_response(
        surface_normal,
        plane_penetration,
        k,
        nu,
        mass,
        velocity_collection,
        external_forces,
    )
    apply_kinematic_friction(
        surface_normal,
        slip_velocity_tol,
        kinetic_mu_forward,
        kinetic_mu_backward,
        kinetic_mu_sideways_array,
        plane_response_force_mag,
        no_contact_point_idx,
        mass,
        tangents,
        velocity_collection,
        external_forces,
    )
    


# apply normal - called by apply_forces
# Here, we modify the original ground reaction -- removing the overall force in
# normal direction. Now, response force has only elastic and damping force, which
# friction force is scaled with. 
@njit(cache=True)
def apply_response(    
    surface_normal,
    plane_penetration,
    k,
    nu,
    mass,
    velocity_collection,
    external_forces,
):
    """
    This function computes the plane force response on the element, in the
    case of contact. Contact model given in Eqn 4.8 Gazzola et. al. RSoS 2018 paper
    is used.

    Parameters
    ----------
    system

    Returns
    -------
    magnitude of the plane response
    """

    # Elastic force response due to penetration
    elastic_force = -k * _batch_product_k_ik_to_ik(plane_penetration,surface_normal)

    # Damping force response due to velocity towards the plane
    element_velocity = node_to_element_velocity(mass=mass, node_velocity_collection=velocity_collection)
    normal_component_of_element_velocity = _batch_dot(surface_normal, element_velocity)
    damping_force = -nu * _batch_product_k_ik_to_ik(
        normal_component_of_element_velocity, surface_normal)

    # Compute total plane response force
    plane_response_force_total = elastic_force + damping_force

    # Check if the rod elements are in contact with plane.
    no_contact_point_idx = np.where(plane_penetration == 0.0)[0]
    # If rod element does not have any contact with plane, plane cannot apply response
    # force on the element. Thus lets set plane response force to 0.0 for the no contact points.
    plane_response_force_total[..., no_contact_point_idx] = 0.0

    # Update the external forces
    elements_to_nodes_inplace(plane_response_force_total, external_forces)

    return (_batch_norm(plane_response_force_total), no_contact_point_idx)


# apply kinematic friction forces - no static frictions, 
# no rolling friction, no rotational velocity in rolling direction
# called by plane_interaction
@njit(cache=True)
def apply_kinematic_friction(    
    surface_normal,
    slip_velocity_tol,
    kinetic_mu_forward,
    kinetic_mu_backward,
    kinetic_mu_sideways_array,
    plane_response_force_mag,
    no_contact_point_idx,
    mass,
    tangents,
    velocity_collection,
    external_forces,
):
    # First compute component of rod tangent in plane. Because friction forces acts in plane not out of plane. Thus
    # axial direction has to be in plane, it cannot be out of plane. We are projecting rod element tangent vector in
    # to the plane. So friction forces can only be in plane forces and not out of plane.
    tangent_along_normal_direction = _batch_dot(surface_normal, tangents)
    tangent_perpendicular_to_normal_direction = tangents - _batch_product_k_ik_to_ik(
        tangent_along_normal_direction, surface_normal
    )
    tangent_perpendicular_to_normal_direction_mag = _batch_norm(
        tangent_perpendicular_to_normal_direction
    )
    # Normalize tangent_perpendicular_to_normal_direction. This is axial direction for plane. Here we are adding
    # small tolerance (1e-10) for normalization, in order to prevent division by 0.
    axial_direction = _batch_product_k_ik_to_ik(
        1 / (tangent_perpendicular_to_normal_direction_mag + 1e-14),
        tangent_perpendicular_to_normal_direction,
    )
    element_velocity = node_to_element_velocity(mass=mass, node_velocity_collection=velocity_collection)
    # first apply axial kinetic friction
    velocity_mag_along_axial_direction = _batch_dot(element_velocity, axial_direction)
    velocity_along_axial_direction = _batch_product_k_ik_to_ik(
        velocity_mag_along_axial_direction, axial_direction
    )

    # Friction forces depends on the direction of velocity, in other words sign
    # of the velocity vector.
    velocity_sign_along_axial_direction = np.sign(velocity_mag_along_axial_direction)
    # Check top for sign convention
    kinetic_mu = 0.5 * (
        kinetic_mu_forward * (1 + velocity_sign_along_axial_direction)
        + kinetic_mu_backward * (1 - velocity_sign_along_axial_direction)
    )
    # Call slip function to check if elements slipping or not
    slip_function_along_axial_direction = find_slipping_elements(
        velocity_along_axial_direction, slip_velocity_tol
    )

    # Now rolling kinetic friction
    rolling_direction = _batch_cross(axial_direction, surface_normal)
    velocity_mag_along_rolling_direction = _batch_dot(element_velocity, rolling_direction)
    velocity_along_rolling_direction = _batch_product_k_ik_to_ik(
        velocity_mag_along_rolling_direction, rolling_direction
    )
    slip_function_along_rolling_direction = find_slipping_elements(
        velocity_along_rolling_direction, slip_velocity_tol
    )
    # Compute unitized total slip velocity vector. We will use this to distribute the weight of the rod in axial
    # and rolling directions. 
    unitized_total_velocity = element_velocity/_batch_norm(element_velocity + 1e-14)
    # Apply kinetic friction in axial direction.
    kinetic_friction_force_along_axial_direction = -(
        (1.0 - slip_function_along_axial_direction)
        * kinetic_mu
        * plane_response_force_mag
        * _batch_dot(unitized_total_velocity, axial_direction)
        * axial_direction
    )
    # If rod element does not have any contact with plane, plane cannot apply friction
    # force on the element. Thus lets set kinetic friction force to 0.0 for the no contact points.
    kinetic_friction_force_along_axial_direction[..., no_contact_point_idx] = 0.0
    elements_to_nodes_inplace(
        kinetic_friction_force_along_axial_direction, external_forces
    )
    # Apply kinetic friction in rolling direction.
    kinetic_friction_force_along_rolling_direction = -(
        (1.0 - slip_function_along_rolling_direction)
        * kinetic_mu_sideways_array
        * plane_response_force_mag
        * _batch_dot(unitized_total_velocity, rolling_direction)
        * rolling_direction
    )
    # If rod element does not have any contact with plane, plane cannot apply friction
    # force on the element. Thus lets set kinetic friction force to 0.0 for the no contact points.
    kinetic_friction_force_along_rolling_direction[..., no_contact_point_idx] = 0.0
    elements_to_nodes_inplace(
        kinetic_friction_force_along_rolling_direction, external_forces
    )
