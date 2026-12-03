import numpy as np
import numpy as np
from vision import project_to_camera
import cv2


# --- defining constants ---

speed_conv_factor = 0.365239185 # value resulting from the script calibrate_speed_conv_factor.ipynb
dist_btwn_wheels = 95 # measured directly from the thymio

# --- parameters to tune ---

# variance on the position estimate from odometry, calibrated and then tuned through testing the kalman and plotting the variance-covariance ellipse
qp = 0.08187005706172469 # * 30 
# variance on position x measurement from the camera, calibrated and resulting std is about 0.157704mm
rpx = 0.024870551616
# variance on position y measurement, calibrated and resulting std is about 0.227414
rpy = 0.051717127396
# variance on camera theta measurement, calibrated and resulting std about 0.006731rad
rt = 0.000045306361 
# variance on theta estimate from odometry, calibrated and then tuned through testing the kalman and plotting the variance-covariance ellipse
qt = 2.2492345665530437e-05 

# tuning during testing of the kalman
# qt = 0.0081 

def wrap_angle(theta):
    """
    This function is used to wrap the angle to a value between
    -pi and pi to be consistent with the camera scale.
    :param theta: the angle to be wrapped
    :return: the wrapped angle
    """
    return (theta+np.pi)%(2*np.pi) - np.pi


def compute_odometry(vl_raw, vr_raw, old_heading, Ts):
    """
    This function computes the odometry estimates of how much
    the state (X, Y, theta) has changed over one timestep.
    :param vl_raw: the raw speed of the left wheel in thymiounits
    :param vr_raw: the raw speed of the right wheel in thymiounits
    :param old_heading: the old angle that the robot was oriented
    :param Ts: the change in time
    :return dx: the change in the x position over one timestep Ts
    :return dy: the change in the y position over one timestep Ts
    :return dtheta: the change in the theta over one timestep Ts
    :return new_heading: the new angle that the robot is oriented
    :return avg_v: the average speed of the 2 wheels in mm/s
    """
    # compute linear speeds first
    vl_conv = vl_raw*speed_conv_factor
    vr_conv = vr_raw*speed_conv_factor
    avg_v = (vl_conv + vr_conv) / 2
    # compute angular speed
    omega = (vl_conv - vr_conv) / dist_btwn_wheels
    dtheta = omega*Ts
    dx = avg_v * np.cos(old_heading+dtheta/2)*Ts
    dy = avg_v * np.sin(old_heading+dtheta/2)*Ts
    return dx, dy, dtheta, avg_v


def kalman_filter_main(x_est_prev, P_est_prev, vl_raw, vr_raw, robot_pose_cam, detection_valid, Ts):
    """
    This function performs an extended kalman filter to smooth the trajectory of the robot by combining
    odometry and measurements from the camera.
    :param x_est_prev: the current estimate of the state (X, Y, theta)
    :param P_est_prev: the variance-covariance matrix of the current state estimate
    :param vl_raw: the raw speed of the robot's left wheel in thymiounits
    :param vr_raw: the raw speed of the robot's right wheel in thymiounits
    :param robot_pose_cam: the camera estimate of the robot's position (X, Y, theta)
    :param detection_valid: a boolean representing whether the thymio is hidden from the camera
    :param Ts: the length of the timestep
    :return a value representing the new estimate of the robot's state (X,Y,theta) x_est, and the associated
    variance-covariance matrix of that value P_est
    """
    old_heading = x_est_prev[2,0]
    dx, dy, dtheta, avg_v = compute_odometry(vl_raw, vr_raw, old_heading, Ts)
    # u represents inputs from the odometry
    u = np.array([[dx], [dy], [dtheta]])
    # define A, the state transition matrix which propagates change in state estimate
    A = np.array([
        [1, 0, -avg_v*Ts*np.sin(old_heading+dtheta/2)],
        [0, 1, avg_v*Ts*np.cos(old_heading+dtheta/2)],
        [0, 0, 1]
    ])
    # define Q, variance of the state estimates from odometry
    Q = np.array([
        [qp, 0, 0],
        [0, qp, 0],
        [0, 0, qt]]) 
    x_est_a_priori = x_est_prev + u
    x_est_a_priori[2,0] = wrap_angle(x_est_a_priori[2,0])
    P_est_a_priori = np.dot(A, np.dot(P_est_prev, A.T)) + Q
    # if camera sees the thymio
    if detection_valid: 
        # define y, estimate of the state from the camera
        y = np.array([[robot_pose_cam[0]], 
                      [robot_pose_cam[1]],
                      [robot_pose_cam[2]]])
        H = np.eye(3)
        # define R, variance of the state estimates from the camera
        R = np.array([[rpx, 0, 0], [0, rpy, 0], [0, 0, rt]])
        # calculate innovation i (how much the measurement from camera differs from the odometry estimate)
        i = y - np.dot(H, x_est_a_priori)
        i[2,0] = wrap_angle(i[2,0])
        S = np.dot(H, np.dot(P_est_a_priori, H.T)) + R
        K = np.dot(P_est_a_priori, np.dot(H.T, np.linalg.inv(S)))
        x_est = x_est_a_priori + np.dot(K,i)
        x_est[2,0] = wrap_angle(x_est[2,0])
        P_est = P_est_a_priori - np.dot(K,np.dot(H, P_est_a_priori))
        return x_est, P_est
    # camera can't see the thymio so we only use odometry
    return x_est_a_priori, P_est_a_priori


def covariance_ellipse(x_est, P_est, n_sigma, n_points=40):
    """
    This function calculates the n-sigma confidence ellipse
    from the variance-covariance matrix outputted by the filter.
    :param x_est: the estimate of the state from the filter 
        (X, Y, theta)
    :param P_est: the variance-covariance matrix of the filter's 
        state estimate
    :param n_sigma: the number of standard deviations that should
        be considered in the ellipse (ex. 2-sigma confidence ellipse
        gives us 86% probability that the thymio is inside)
    :param n_points: the number of points used to convert the drawn
        circle into an ellipse for the pixel camera representation
    :return an ellipse in the form that is necessary for the
        project_to_camera function and that is translated from the origin
        to the thymio's estimated position so that it appears on top of him
    """
    cov = np.asarray(P_est)[:2, :2]                    
    eigvals, eigvecs = np.linalg.eigh(cov)            
    radii = n_sigma * np.sqrt(eigvals) 
    t = np.linspace(0, 2 * np.pi, n_points)
    circle = np.stack([np.cos(t), np.sin(t)])          
    points = eigvecs @ (radii[:, None] * circle)     
    return (points + np.asarray(x_est)[:2].reshape(2, 1)).T


def draw_covariance_ellipse(frame, x_est, P_est, to_camera, detection_valid, n_sigma=2.0):
    """
    This function draws the confidence ellipse obtained from the previous function onto
    the camera view.
    :param frame: the view of the camera
    :param x_est: the estimate of the state from the filter 
        (X, Y, theta)
    :param P_est: the variance-covariance matrix of the filter's 
        state estimate
    :param to_camera: computes all the ellipse points' locations from mm to pixels
    :param detection_valid: boolean flag that tells whether the thymio is hidden from
        the camera
    :param n_sigma: represents the number of standard deviations from the mean we want
        to consider (default is 2 so that we have the 86% confidence ellipse)
    :return frame: the new camera view with the plotted ellipse on the position of the
        thymio
    """
    color = (0, 255, 0) if detection_valid else (255, 0, 0)
    pts = project_to_camera(covariance_ellipse(x_est, P_est, n_sigma), to_camera)
    cv2.polylines(frame, [pts], True, color, 2)
    return frame 
