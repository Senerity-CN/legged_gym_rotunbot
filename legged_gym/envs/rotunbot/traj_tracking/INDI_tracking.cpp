/*
Auther: FPY
Last Update Time: 2024.7.22
*/

#include <ros/ros.h>
#include <std_msgs/Int16.h>
#include <std_msgs/Float32MultiArray.h>
#include <std_msgs/Float64MultiArray.h>
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <sensor_msgs/Imu.h>
#include <tf/transform_datatypes.h>
#include <geometry_msgs/Vector3.h>
#include <geometry_msgs/Quaternion.h>
#include <geometry_msgs/Twist.h>
#include <geometry_msgs/PoseStamped.h>
#include <math.h>
#include "Eigen/Dense"
#include "boost/timer.hpp"

// zhuzhou
// const double I_sy = 0.888, I_fy = 0.0559, I_py = 0.0618;
// const double f_x_sta = 3.62, f_x_kin = 1.2, epsilon_x = 0.75;  //8.1
// fuzhou
// const double I_sx = 0.702, I_fx = 0.206, I_px = 0.156;
// const double F_fy = -26.0, epsilon_y = 1;//1
// const double m_s = 13.491, m_f = 10.849, m_p = 15.905, m_model_x = 14.56, m_model_y = -4.5;
// const double l = 0.215, r = 0.3, g = 9.8, k_model_x = 5.6, k_model_y_r = -24*9.8*0.01, k_model_y_l = -24*9.8*0.02, M_model_y = -40.5;
// std_msgs::Int16 current, current2;
// double input_torque_x = 0, input_torque_y = 0;
// double dtorque_x = 0, dtorque_y = 0;
// const int control_state = 3 + 2;
// const int input_state = 1 + 1;
// const int control_length = 1; //控制步长
// Eigen::Matrix<double, input_state * control_length, 1> u = Eigen::Matrix<double, input_state * control_length, 1>::Zero();
// Eigen::Matrix<double, input_state, 1> ulast = Eigen::Matrix<double, input_state, 1>::Zero();

const double pi = 3.1415926;
const double radius = 0.3, r = 0.3;
const int sys_state = 3 + 4 + 2;
const int pre_length = 25; //生成预测轨迹的步数

int control_type = 1;
double Ts = 0.025;
int frequency = 20;

typedef struct{
    double e;
    double kp;
    double ki;
    double kd;
    double i_sum;
    double last_e;
    double output;
    double output_filtered;
}PID_struct;
typedef struct{
    double sensor_value;
    double last_sensor_value;
    double last_sensor_value2;
    double output_value;
    double sensor_derivate;
    double derivate_record[11] = {0};
    double error;
    double error_int;
    double KP;
    double KI;
    double K3;
}Filter;

PID_struct PID_v, PID_roll, PID_yaw, PID_X, PID_ROLL, PID_Y;
Filter acc_main, acc_sub, dzfm, dzfs;

double v_store[7] = {0};
double yaw_des_store[5] = {0.0};
Eigen::Matrix<double, sys_state, 1> xr = Eigen::Matrix<double, sys_state, 1>::Zero();

/*
    xr(0, 0)：机器人位置的全局x坐标
    xr(1, 0)：机器人位置的全局y坐标
    xr(2, 0)：机器人的yaw角
    xr(3, 0)：机器人当前时刻的速度
    xr(4, 0)：机器人上一时刻的速度
    xr(5, 0)：机器人当前时刻的roll角
    xr(6, 0)：机器人上一时刻的roll角
    xr(7, 0): roll velocity
*/

void odomCallback(const nav_msgs::Odometry& msg){
    xr(0, 0) = msg.pose.pose.position.x;
    xr(1, 0) = msg.pose.pose.position.y;
    xr(2, 0) = tf::getYaw(msg.pose.pose.orientation);
    // std::cout << "yaw from callback = " << xr(2, 0)<<std::endl;
    while(xr(2, 0) > 3.1415927){
        xr(2, 0) = xr(2, 0) - 2 * pi;
    }
    while(xr(2, 0) < -3.1415927){
        xr(2, 0) = xr(2, 0) + 2 * pi;
    }

    v_store[6] = msg.twist.twist.linear.x;
    for(int i = 0; i < 5; i++){
        v_store[i] = v_store[i + 1];
        v_store[6] += v_store[i];
    }
    v_store[5] = msg.twist.twist.linear.x;

    xr(4, 0) = v_store[0];
    // xr(3, 0) = v_store[6]/6;
    xr(3, 0) = v_store[5];
}

double roll, pitch, yaw, roll1, pitch1, yaw1; 
double alpha, dalpha, beta, dbeta;
double roll_v[4] = {0};//[0]=roll_last, [1]=roll_v, [2]=roll2_last, [3]=roll2_v
double pitch_v[2] = {0};//[0]=pitch_last, [1]=pitch_v

void IMUCallback(const sensor_msgs::Imu &msg)
{
    tf::Quaternion quat;
    tf::quaternionMsgToTF(msg.orientation, quat);
    tf::Matrix3x3 q_r = tf::Matrix3x3(quat);
    q_r.getRPY(roll, pitch, yaw);
    roll = (roll - (0.0187-0.006) + 0.04 - 0.029)*(-1);
    // if(fabs(roll) < 0.0015){
    //     roll = 0;
    // }
    pitch = (pitch+0.05)*(-1);
    pitch_v[1] = (pitch - pitch_v[0]) / Ts;
    pitch_v[0] = pitch;
    alpha = pitch;
    dalpha = msg.angular_velocity.y*r;
    roll_v[1] = (roll - roll_v[0]) / Ts;
    roll_v[0] = roll;
    xr(8, 0) = -1*msg.angular_velocity.x;
    // std::cout << "roll in imu = " << roll << std::endl;
    // std::cout << "pitch in imu = " << pitch << std::endl;
    // std::cout << "yaw in imu = " << yaw << std::endl;
}

void IMU2Callback(const sensor_msgs::Imu &msg)
{
    tf::Quaternion quat;
    tf::quaternionMsgToTF(msg.orientation, quat);
    tf::Matrix3x3 q_r = tf::Matrix3x3(quat);
    q_r.getRPY(roll1, pitch1, yaw1);
    // std::cout<<"original roll in imu2 = "<<roll1<<std::endl;
    roll1 = (roll1 - 1.4935);//pi/2;
    // if(fabs(roll1) < 0.0015){
    //     roll1 = 0;
    // }
    roll_v[3] = (roll1 - roll_v[2]) / Ts;
    roll_v[2] = roll1;
    beta = roll1;// + roll;
    dbeta = msg.angular_velocity.x;//+roll_v[1];
    // std::cout << "roll in imu2 = " << roll1 << std::endl;
    // std::cout<<" dbeta = "<<dbeta<<std::endl;
    // std::cout << "pitch in imu2 = " << pitch1 << std::endl;
    // std::cout << "yaw in imu2 = " << yaw1 << std::endl;
}

void rollCallback(const std_msgs::Float64MultiArray& msg){
    xr(5, 0) = msg.data[0] * 3.14 / 180;
    xr(6, 0) = msg.data[0] * 3.14 / 180 - msg.data[1] * 3.14 / 180 * Ts;
    xr(7, 0) = msg.data[1];
}

double torque_x_real = 0, torque_y_real = 0;
void torqueCallback(const std_msgs::Float32MultiArray& msg){
    torque_x_real = msg.data[0] * -1*0.102 * 51.89;
    torque_y_real = msg.data[1] * 0.03 * 135.72;
}
// double torque_x_test = 0;
// void t_testCallback(const std_msgs::Int16& msg){
//     torque_x_test = msg.data*0.102 * 51.89/1000.0;
// }

int traj_receive_flag = 1;
int receive_count = 0;
int max_count = 0;
int pose_count = 0;
nav_msgs::Path Traj_path;
void TrajCallback(const nav_msgs::Path& msg){
    if(receive_count == 10000000000000){
        traj_receive_flag = 1;
        receive_count = 0;
    }
    if(traj_receive_flag == 1){
        traj_receive_flag = 0;
        Traj_path = msg;
        max_count = Traj_path.poses.size() - 1;
        pose_count = 0;
        std::cout << "Path received! number of poses in the path = " << Traj_path.poses.size() << std::endl;
    }
    receive_count++;
}

int main (int argc, char **argv)
{
    ros::init(argc, argv, "kinetie_tracking_PID");
    ros::NodeHandle n;

    ros::Publisher ref_path_pub_ = n.advertise<nav_msgs::Path>("/ref_path", 10); //zhudiaole
    ros::Publisher cmd_pub_ = n.advertise<geometry_msgs::Twist>("/cmd_vel", 10);
    ros::Publisher velocity_pub = n.advertise<nav_msgs::Path>("/Velocity", 10);
    // ros::Publisher current_pub = n.advertise<std_msgs::Int16>("/current", 1000); //zhudiaole
    // ros::Publisher current_pub2 = n.advertise<std_msgs::Int16>("/current2", 1000); //zhudiale
    // ros::Publisher test_pub = n.advertise<std_msgs::Float64MultiArray>("/roll_test",150);

    ros::Subscriber odom_sub_ = n.subscribe("/odom", 1, odomCallback);
    ros::Subscriber Traj_sub = n.subscribe("/Dftpav_path", 1, TrajCallback);
    // ros::Subscriber imu_sub_ = n.subscribe("/imu", 100, IMUCallback);
    // ros::Subscriber imu2_sub_ = n.subscribe("/imu2", 1000, IMU2Callback);
    // ros::Subscriber roll_sub_ = n.subscribe("/roll_average_msgs", 1000, rollCallback);
    // ros::Subscriber torque_sub = n.subscribe("/control_msgs", 1000, torqueCallback);
    // ros::Subscriber T_test = n.subscribe("/torque_test", 1000, t_testCallback);
    // ros::Subscriber traNum_sub_ = n.subscribe("/tra_num", 10, traNumCallback);
    // Eigen::MatrixXd xdt = Eigen::MatrixXd::Zero(control_state*(pre_length + 1), 1);

    ros::Time start_time = ros::Time::now();
    ros::Time now_time = ros::Time::now();

    int tra_num = -1;
    ros::param::get("tra_num", tra_num);
    ros::param::get("control_type", control_type);
    double r_circle, v_circle, a_circle, v_line, a_line, v_8, l_8, a_8, v_sin, l_sin, a_sin;
    ros::param::get("r_circle", r_circle);
    ros::param::get("v_circle", v_circle);
    ros::param::get("a_circle", a_circle);
    ros::param::get("v_line", v_line);
    ros::param::get("a_line", a_line);
    ros::param::get("v_8", v_8);
    ros::param::get("l_8", l_8);
    ros::param::get("a_8", a_8);
    ros::param::get("v_sin", v_sin);
    ros::param::get("l_sin", l_sin);
    ros::param::get("a_sin", a_sin);
    ros::param::get("frequency", frequency);
    Ts = 1.0 / frequency;
    std::cout << "frequency = " << frequency << " Ts = " << Ts <<std::endl;
    double pre_time = 0.0;
    // int pose_count = 0;

    if(tra_num != 8){
        traj_receive_flag = 1;
    }

    double rolld_cal = 0.0, R_cal = 0.0, omiga_cal = 0.0;

    // double dx = 0.0, dy = 0.0;
    // int tra_num = -1, roll_control_type, filter_type, synchro_type, time_delay_x, time_delay_y;
    // double ddxd, ddyd, ddrowd, drowd, rowd = 0;
    // double max_torque_x = 0, max_torque_y = 0;
    // double tx = 0, ty = 0, yaw_hat = 0;
    // double last_desired_roll;
    // double ahead_time;
    // double x_bias, y_bias;
    // double yaw_des_last = 0.0, yaw_des_last2 = 0.0;
 
    // ros::param::get("roll_control_type", roll_control_type);
    // ros::param::get("filter_type", filter_type);
    
    // ros::param::get("synchro_type", synchro_type);
    // ros::param::get("time_delay_x", time_delay_x);
    // ros::param::get("time_delay_y", time_delay_y);
    // ros::param::get("ahead_time", ahead_time);
    // ros::param::get("max_torque_x", max_torque_x);
    // ros::param::get("max_torque_y", max_torque_y);
    // ros::param::get("x_bias", x_bias);
    // ros::param::get("y_bias", y_bias);
    // int ahead_length = std::ceil(ahead_time/Ts);

    //variables about ESO
    // double z1 = 0, z2 = 0, z3 = 0, ESO_error;
    // double dz1, dz2, dz3;
    // double ESO_gain1, ESO_gain2, ESO_gain3;

    //variables about reference model
    // double acc_model_y = 0, vel_model_y = 0, roll_model_y = 0;
    // double acc_model_x = 0, vel_model_x = 0;
    // double vel_model_x_record[8] = {0};
    // double input_torque_y_record[time_delay_y] = {0}; //[u-6, u-5, u-4, u-3, u-2, u-1]
    // double input_torque_x_record[time_delay_x] = {0};
    // double input_torque_y_filter = 0, torque_y_average, torque_y_SE, torque_x_average;

    // switch(tra_num){
    //     case 4 :
    //         last_desired_roll = -atan(r/l_8);
    //         break;
    //     case 2 :
    //         last_desired_roll = -atan(r/l_sin);
    //     default :
    //         last_desired_roll = 0;
    // }
    
    if(control_type != 1){
        PID_X.e = 0;
        PID_X.i_sum = 0;
        PID_X.last_e = 0;
        PID_X.output = 0;
        ros::param::get("PID_X_kp", PID_X.kp);
        ros::param::get("PID_X_ki", PID_X.ki);
        ros::param::get("PID_X_kd", PID_X.kd);
        std::cout << "PID_X: kp = " << PID_X.kp << " ki = " << PID_X.ki << " kd = " << PID_X.kd << std::endl;

        PID_Y.e = 0;
        PID_Y.i_sum = 0;
        PID_Y.last_e = 0;
        PID_Y.output = 0;
        ros::param::get("PID_Y_kp", PID_Y.kp);
        ros::param::get("PID_Y_ki", PID_Y.ki);
        ros::param::get("PID_Y_kd", PID_Y.kd);
        std::cout << "PID_Y: kp = " << PID_Y.kp << " ki = " << PID_Y.ki << " kd = " << PID_Y.kd << std::endl;

        PID_yaw.e = 0;
        PID_yaw.i_sum = 0;
        PID_yaw.last_e = 0;
        PID_yaw.output = 0;
        ros::param::get("PID_yaw_kp", PID_yaw.kp);
        ros::param::get("PID_yaw_ki", PID_yaw.ki);
        ros::param::get("PID_yaw_kd", PID_yaw.kd);
        std::cout << "PID_yaw: kp = " << PID_yaw.kp << " ki = " << PID_yaw.ki << " kd = " << PID_yaw.kd << std::endl;

        // PID_ROLL.e = 0;
        // PID_ROLL.i_sum = 0;
        // PID_ROLL.last_e = 0;
        // PID_ROLL.output = 0;
        // PID_ROLL.output_filtered = 0;
        // ros::param::get("PID_ROLL_kp", PID_ROLL.kp);
        // ros::param::get("PID_ROLL_ki", PID_ROLL.ki);
        // ros::param::get("PID_ROLL_kd", PID_ROLL.kd);
        // std::cout << "PID_ROLL: kp = " << PID_ROLL.kp << " ki = " << PID_ROLL.ki << " kd = " << PID_ROLL.kd << std::endl;

        // acc_main.error_int = 0;
        // acc_main.last_sensor_value = xr(3, 0);
        // acc_main.last_sensor_value2 = 0;
        // acc_main.output_value = 0;
        // ros::param::get("KP_main", acc_main.KP);
        // ros::param::get("KI_main", acc_main.KI);
        // ros::param::get("K3_main", acc_main.K3);

        // acc_sub.error_int = 0;
        // acc_sub.last_sensor_value = -xr(7, 0)*pi/180;//roll_v[1];
        // acc_sub.last_sensor_value2 = 0;
        // acc_sub.output_value = 0;
        // ros::param::get("KP_sub", acc_sub.KP);
        // ros::param::get("KI_sub", acc_sub.KI);
        // ros::param::get("K3_sub", acc_sub.K3);

        // dzfm.error_int = 0;
        // dzfm.last_sensor_value = 0;
        // dzfm.output_value = 0;
        // ros::param::get("KP_sub", dzfm.KP);
        // ros::param::get("KI_sub", dzfm.KI);
        // ros::param::get("K3_sub", dzfm.K3);

        // dzfs.error_int = 0;
        // dzfs.last_sensor_value = 0;
        // dzfs.output_value = 0;
        // ros::param::get("KP_sub", dzfs.KP);
        // ros::param::get("KI_sub", dzfs.KI);
        // ros::param::get("K3_sub", dzfs.K3);

        // ros::param::get("ESO_gain1", ESO_gain1);
        // ros::param::get("ESO_gain2", ESO_gain2);
        // ros::param::get("ESO_gain3", ESO_gain3);
    }else{
        // ros::param::get("test_torque_y", input_torque_y);
        // ros::param::get("test_torque_x", input_torque_x);
    }
    // int time_count = 50;
    
    ros::Rate loop_rate(frequency);
    while(ros::ok()){
        //生成参考轨迹
        //与mpc不同，现在的第一位为当前的期望位置
        if(tra_num == -1){
            start_time = ros::Time::now();
        }else{
            now_time = ros::Time::now();
            pre_time = now_time.toSec() - start_time.toSec(); //- Ts;
            // std::cout << "pre_time = " << pre_time << std::endl;

            nav_msgs::Path ref_path;
            ref_path.header.frame_id = "odom";
            ref_path.header.stamp = now_time;
            geometry_msgs::PoseStamped pose;
            pose.header.frame_id = ref_path.header.frame_id;
            pose.header.stamp = ref_path.header.stamp;

            nav_msgs::Path velocity_record;
            velocity_record.header.frame_id = "odom";
            velocity_record.header.stamp = now_time;
            geometry_msgs::PoseStamped velocity;
            velocity.header.frame_id = ref_path.header.frame_id;
            velocity.header.stamp = ref_path.header.stamp;

            geometry_msgs::Twist Cmd_vel;
            // std_msgs::Float64MultiArray testmessage;
            // testmessage.data.push_back(roll);
            // test_pub.publish(testmessage);
            
            // if(pre_time<0.5){
            //     roll_model_y = roll;
            // }
            // if(time_count == 50){
            //     // roll_model_y = roll;
            //     // vel_model_y = 0;
            //     vel_model_x = xr(3, 0);
            //     time_count = 0;
            // }
            // time_count++;

            // 单一速度直线
            if(tra_num == 0){
                for(int i = 0; i <= pre_length; i++){
                    if(pre_time < v_line / a_line){
                        pose.pose.position.x = 3 + pre_time * pre_time * a_line / 2.0;  //x
                        pose.pose.position.y = 2;                               //y
                        pose.pose.position.z = a_line;                           //ddxd
                        pose.pose.orientation.x = a_line * pre_time;              //v
                        pose.pose.orientation.y = 0;                            //roll
                        pose.pose.orientation.z = 0;                            //ddyd
                        pose.pose.orientation.w = 0;                            //ddrolld
                    }else{
                        pose.pose.position.x = 3 + v_line * (pre_time - v_line / a_line) + v_line*v_line/2/a_line;  //x
                        pose.pose.position.y = 2;                               //y
                        pose.pose.position.z = 0;                           //ddxd
                        pose.pose.orientation.x = v_line;              //v
                        pose.pose.orientation.y = 0;                            //roll
                        pose.pose.orientation.z = 0;                            //ddyd
                        pose.pose.orientation.w = 0;                            //ddrolld
                    }
                    ref_path.poses.push_back(pose);
                    pre_time = pre_time + Ts;
                }
            }

            // 变速度折线
            if(tra_num == 1){
                for(int i = 0; i <= pre_length; i++){
                    if(pre_time < 10){
                        pose.pose.position.x = 5 + pre_time * 0.5;
                        pose.pose.position.y = 5;
                        pose.pose.position.z = 0;
                        pose.pose.orientation.x = 0.5; //v
                        pose.pose.orientation.y = 0.0; //roll
                        pose.pose.orientation.z = 0.0;
                    }else if(pre_time < 30){
                        pose.pose.position.x = 5 + pre_time * 0.5;
                        pose.pose.position.y = 5 + (pre_time - 10) * 0.5;
                        pose.pose.position.z = 0;
                        pose.pose.orientation.x = 0.5 * sqrt(2.0); //v
                        pose.pose.orientation.y = 0.0; //roll
                        pose.pose.orientation.z = pi / 4.0;
                    }else if(pre_time < 40){
                        pose.pose.position.x = 5 + pre_time * 0.5;
                        pose.pose.position.y = 15;
                        pose.pose.position.z = 0;
                        pose.pose.orientation.x = 0.5; //v
                        pose.pose.orientation.y = 0.0; //roll
                        pose.pose.orientation.z = 0.0;
                    }else{
                        pose.pose.position.x = 25;
                        pose.pose.position.y = 15;
                        pose.pose.position.z = 0;
                        pose.pose.orientation.x = 0.0; //v
                        pose.pose.orientation.y = 0.0; //roll
                        pose.pose.orientation.z = 0.0;
                    }
                    ref_path.poses.push_back(pose);

                    pre_time = pre_time + Ts;
                }
            }
            
            //sin曲线
            if(tra_num == 2){
                for(int i = 0; i <= pre_length; i++){
                    if(pre_time>2 && pre_time < v_sin/a_sin+2){
                        double t = pre_time - 2;
                        pose.pose.position.x = 5 + t * t * a_sin / 2.0;
                        pose.pose.position.y = 5;
                        pose.pose.position.z = a_sin;
                        pose.pose.orientation.x = a_sin * t; //v
                        pose.pose.orientation.y = 0.0; //roll
                        pose.pose.orientation.z = 0.0;
                        pose.pose.orientation.w = 0.0;
                    }else if(pre_time >= v_sin/a_sin+2){
                        double t = pre_time - 2;
                        pose.pose.position.x = 5 + v_sin*v_sin/2.0/a_sin + v_sin*(t - v_sin/a_sin);
                        pose.pose.position.y = 5 + l_sin - l_sin * cos(v_sin/l_sin*(t - v_sin/a_sin));
                        pose.pose.position.z = v_sin*v_sin/2.0/l_sin * sin(2.0*v_sin/l_sin*(t - v_sin/a_sin)) / sqrt(1+pow(sin(v_sin/l_sin*(t - v_sin/a_sin)), 2));
                        // pose.pose.orientation.z = atan(-(3.0 * 0.2) / 0.6 * cos((t - 5) * 0.2 + pi / 2));
                        pose.pose.orientation.x = v_sin * sqrt(1+pow(sin(v_sin/l_sin*(t - v_sin/a_sin)), 2)); //v
                        pose.pose.orientation.y = -atan(r/l_sin * cos(v_sin/l_sin*(t - v_sin/a_sin)) / pow(1+pow(sin(v_sin/l_sin*(t - v_sin/a_sin)), 2), 1.5)); //roll
                        pose.pose.orientation.z = atan(sin(v_sin/l_sin*(t - v_sin/a_sin)));
                        pose.pose.orientation.w = 0.0;
                    }
                    while(pose.pose.orientation.z > 3.1415927){
                        pose.pose.orientation.z = pose.pose.orientation.z - 2 * pi;
                    }
                    // std::cout << "i = " << i << " yaw = " << pose.pose.orientation.z << std::endl;
                    ref_path.poses.push_back(pose);

                    pre_time = pre_time + Ts;
                }
            }

            //圆
            if(tra_num == 3){
                for(int i = 0; i <= pre_length; i++){
                    if(pre_time < (v_circle / a_circle)){
                        pose.pose.position.x = 3 + pre_time * pre_time * a_circle / 2.0;  //x
                        pose.pose.position.y = 2;                                        //y
                        pose.pose.position.z = a_circle;                                 //ddxd
                        pose.pose.orientation.x = a_circle * pre_time;                   //v
                        pose.pose.orientation.y = 0;                                     //roll
                        pose.pose.orientation.z = 0;                                     //ddyd
                        pose.pose.orientation.w = 0;                                     //ddrolld
                    }else{
                        pose.pose.position.x = 3 + r_circle * sin(v_circle/r_circle * (pre_time - v_circle/a_circle))+v_circle*v_circle/2/a_circle;
                        pose.pose.position.y = 2 - r_circle * cos(v_circle/r_circle * (pre_time - v_circle/a_circle))+r_circle;
                        pose.pose.position.z = 0;
                        pose.pose.orientation.x = v_circle;
                        pose.pose.orientation.y = -atan(r / r_circle);
                        pose.pose.orientation.z = (pre_time - v_circle/a_circle) * v_circle / r_circle;
                        while(pose.pose.orientation.z > pi){
                            pose.pose.orientation.z -= 2*pi;
                        }
                        while(pose.pose.orientation.z < -pi){
                            pose.pose.orientation.z += 2*pi;
                        }
                        pose.pose.orientation.w = 0;
                    }
                    ref_path.poses.push_back(pose);
                    pre_time = pre_time + Ts;
                }
            }

            //Lemniscate of Gerono
            if(tra_num == 4){
                for(int i = 0; i <= pre_length; i++){
                    if(pre_time>2 && pre_time < v_8 / a_8 + 2){
                        double t = pre_time - 2;
                        pose.pose.position.x = 5 + t * t * a_8 / 2.0;
                        pose.pose.position.y = 5;
                        pose.pose.position.z = a_8;
                        pose.pose.orientation.x = a_8 * t; //v
                        pose.pose.orientation.y = -0.0; //roll
                        pose.pose.orientation.z = 0.0;
                        pose.pose.orientation.w = 0.0;
                        // pose.pose.position.x = 3 + pre_time * pre_time * a_8 / 2.0;
                        // pose.pose.position.y = 2;
                        // pose.pose.position.z = a_8;
                        // pose.pose.orientation.x = a_8 * pre_time; //v
                        // pose.pose.orientation.y = 0.0; //roll
                        // pose.pose.orientation.z = 0.0;
                        // pose.pose.orientation.w = 0.0;
                    }else if(pre_time >= v_8 / a_8 + 2){ 
                        double t = pre_time - 2;
                        pose.pose.position.x = 5 + v_8*v_8/2.0/a_8 + l_8 / 2.0 * sin(2.0 * v_8 / l_8 * (t - v_8/a_8));
                        pose.pose.position.y = l_8 + 5 - l_8 * cos(v_8 / l_8 * (t - v_8/a_8));
                        pose.pose.position.z = v_8*v_8/l_8/2.0 * (sin(2.0*v_8/l_8*(t - v_8/a_8)) - 2.0*sin(4.0*v_8/l_8*(t - v_8/a_8))) / 
                            sqrt(pow(sin(v_8/l_8*(t - v_8/a_8)), 2) + pow(cos(2.0*v_8/l_8*(t - v_8/a_8)), 2));
                        pose.pose.orientation.x = v_8 * sqrt(pow(sin(v_8/l_8*(t - v_8/a_8)), 2) + pow(cos(2.0*v_8/l_8*(t - v_8/a_8)), 2));
                        pose.pose.orientation.y = -atan(r / l_8 * (cos(v_8/l_8*(t - v_8/a_8)) + sin(2.0*v_8/l_8*(t - v_8/a_8))*sin(v_8/l_8*(t - v_8/a_8))) /
                            pow(pow(sin(v_8/l_8*(t - v_8/a_8)), 2) + pow(cos(2.0*v_8/l_8*(t - v_8/a_8)), 2), 1.5)); //-0.027
                        pose.pose.orientation.z = atan(sin(v_8/l_8 * (t - v_8/a_8))/cos((t - v_8/a_8) * 2*v_8/l_8));
                        if(cos((t - v_8/a_8) * 2*v_8/l_8) < 0.0){
                            pose.pose.orientation.z = pose.pose.orientation.z + pi;
                        }
                        if(pose.pose.orientation.z > pi){
                            pose.pose.orientation.z = pose.pose.orientation.z - 2 * pi;
                        }
                        pose.pose.orientation.w = 0.0;
                        // pose.pose.position.x = 3 + v_8*v_8/2.0/a_8 + l_8 / 2.0 * sin(2.0 * v_8 / l_8 * (pre_time - v_8/a_8));
                        // pose.pose.position.y = l_8 + 2 - l_8 * cos(v_8 / l_8 * (pre_time - v_8/a_8));
                        // pose.pose.position.z = v_8*v_8/l_8/2.0 * (sin(2.0*v_8/l_8*(pre_time - v_8/a_8)) - 2.0*sin(4.0*v_8/l_8*(pre_time - v_8/a_8))) / 
                        //     sqrt(pow(sin(v_8/l_8*(pre_time - v_8/a_8)), 2) + pow(cos(2.0*v_8/l_8*(pre_time - v_8/a_8)), 2));
                        // pose.pose.orientation.x = v_8 * sqrt(pow(sin(v_8/l_8*(pre_time - v_8/a_8)), 2) + pow(cos(2.0*v_8/l_8*(pre_time - v_8/a_8)), 2));
                        // pose.pose.orientation.y = -atan(r / l_8 * (cos(v_8/l_8*(pre_time - v_8/a_8)) + sin(2.0*v_8/l_8*(pre_time - v_8/a_8))*sin(v_8/l_8*(pre_time - v_8/a_8))) /
                        //     pow(pow(sin(v_8/l_8*(pre_time - v_8/a_8)), 2) + pow(cos(2.0*v_8/l_8*(pre_time - v_8/a_8)), 2), 1.5)); //-0.027
                        // pose.pose.orientation.z = atan(sin(v_8/l_8 * (pre_time - v_8/a_8))/cos((pre_time - v_8/a_8) * 2*v_8/l_8));
                        // if(cos((pre_time - v_8/a_8) * 2*v_8/l_8) < 0.0){
                        //     pose.pose.orientation.z = pose.pose.orientation.z + pi;
                        // }
                        // if(pose.pose.orientation.z > pi){
                        //     pose.pose.orientation.z = pose.pose.orientation.z - 2 * pi;
                        // }
                        // pose.pose.orientation.w = 0.0;
                    }
                    // std::cout << "i = " << i << " yaw = " << pose.pose.orientation.z << std::endl;
                    ref_path.poses.push_back(pose);

                    pre_time = pre_time + Ts;
                }
            }

            //roll tracking test
            if(tra_num == 5){
                for(int i = 0; i <= pre_length; i++){
                    if(pre_time < 30){
                        pose.pose.position.x = 3;
                        pose.pose.position.y = 2;
                        pose.pose.position.z = 0;
                        pose.pose.orientation.x = 0;
                        pose.pose.orientation.y = 0;
                        pose.pose.orientation.z = 0;
                        pose.pose.orientation.w = 0;
                    }else if(pre_time < 60){
                        pose.pose.position.x = 3;
                        pose.pose.position.y = 2;
                        pose.pose.position.z = 0;
                        pose.pose.orientation.x = 0;
                        pose.pose.orientation.y = -0.15;
                        pose.pose.orientation.z = 0;
                        pose.pose.orientation.w = 0;
                    }else if(pre_time < 90){
                        pose.pose.position.x = 3;
                        pose.pose.position.y = 2;
                        pose.pose.position.z = 0;
                        pose.pose.orientation.x = 0;
                        pose.pose.orientation.y = -0.1;
                        pose.pose.orientation.z = 0;
                        pose.pose.orientation.w = 0;
                    }else if(pre_time < 120){
                        pose.pose.position.x = 3;
                        pose.pose.position.y = 2;
                        pose.pose.position.z = 0;
                        pose.pose.orientation.x = 0;
                        pose.pose.orientation.y = -0.05;
                        pose.pose.orientation.z = 0;
                        pose.pose.orientation.w = 0;
                    }else if(pre_time < 150){
                        pose.pose.position.x = 3;
                        pose.pose.position.y = 2;
                        pose.pose.position.z = 0;
                        pose.pose.orientation.x = 0;
                        pose.pose.orientation.y = 0;
                        pose.pose.orientation.z = 0;
                        pose.pose.orientation.w = 0;
                    }else if(pre_time < 210){
                        pose.pose.position.x = 3;
                        pose.pose.position.y = 2;
                        pose.pose.position.z = 0;
                        pose.pose.orientation.x = 0;
                        pose.pose.orientation.y = 0.15;
                        pose.pose.orientation.z = 0;
                        pose.pose.orientation.w = 0;
                    }else {
                        pose.pose.position.x = 3;
                        pose.pose.position.y = 2;
                        pose.pose.position.z = 0;
                        pose.pose.orientation.x = 0;
                        pose.pose.orientation.y = 0;
                        pose.pose.orientation.z = 0;
                        pose.pose.orientation.w = 0;
                    }
                    ref_path.poses.push_back(pose);
                    pre_time = pre_time + Ts;
                }
            }

            if(tra_num == 6){
                for(int i = 0; i <= pre_length; i++){
                    if(pre_time < 5){
                        pose.pose.position.x = 3;
                        pose.pose.position.y = 2;
                        pose.pose.position.z = 0;
                        pose.pose.orientation.x = 0;
                        pose.pose.orientation.y = 0.03 * pre_time;
                        pose.pose.orientation.z = 0;
                        pose.pose.orientation.w = 0;
                    }else if(pre_time < 15){
                        pose.pose.position.x = 3;
                        pose.pose.position.y = 2;
                        pose.pose.position.z = 0;
                        pose.pose.orientation.x = 0;
                        pose.pose.orientation.y = 0.15 - 0.03 * (pre_time - 5);
                        pose.pose.orientation.z = 0;
                        pose.pose.orientation.w = 0;
                    }else if(pre_time < 25){
                        pose.pose.position.x = 3;
                        pose.pose.position.y = 2;
                        pose.pose.position.z = 0;
                        pose.pose.orientation.x = 0;
                        pose.pose.orientation.y = -0.15 + 0.03 * (pre_time - 15);
                        pose.pose.orientation.z = 0;
                        pose.pose.orientation.w = 0;
                    }else if(pre_time < 35){
                        pose.pose.position.x = 3;
                        pose.pose.position.y = 2;
                        pose.pose.position.z = 0;
                        pose.pose.orientation.x = 0;
                        pose.pose.orientation.y = 0.15 - 0.03 * (pre_time - 25);
                        pose.pose.orientation.z = 0;
                        pose.pose.orientation.w = 0;
                    }else if(pre_time < 45){
                        pose.pose.position.x = 3;
                        pose.pose.position.y = 2;
                        pose.pose.position.z = 0;
                        pose.pose.orientation.x = 0;
                        pose.pose.orientation.y = -0.15 + 0.03 * (pre_time - 35);
                        pose.pose.orientation.z = 0;
                        pose.pose.orientation.w = 0;
                    }else if(pre_time < 55){
                        pose.pose.position.x = 3;
                        pose.pose.position.y = 2;
                        pose.pose.position.z = 0;
                        pose.pose.orientation.x = 0;
                        pose.pose.orientation.y = 0.15 - 0.03 * (pre_time - 45);
                        pose.pose.orientation.z = 0;
                        pose.pose.orientation.w = 0;
                    }else {
                        pose.pose.position.x = 3;
                        pose.pose.position.y = 2;
                        pose.pose.position.z = 0;
                        pose.pose.orientation.x = 0;
                        pose.pose.orientation.y = 0;
                        pose.pose.orientation.z = 0;
                        pose.pose.orientation.w = 0;
                    }
                    ref_path.poses.push_back(pose);
                    pre_time = pre_time + Ts;
                }
            }

            if(tra_num == 7){
                for(int i = 0; i <= pre_length; i++){
                    pose.pose.position.x = 3;
                    pose.pose.position.y = 2;
                    pose.pose.position.z = 0;
                    pose.pose.orientation.x = 0;
                    pose.pose.orientation.y = 0.15 * sin(0.05 * pre_time);
                    pose.pose.orientation.z = 0;
                    pose.pose.orientation.w = -0.05*0.05*0.15 * sin(0.05 * pre_time);
                    ref_path.poses.push_back(pose);
                    pre_time = pre_time + Ts;
                }
            }

            //receive trajectory from planning node
            if(tra_num == 8 && traj_receive_flag == 0){
                for(int i = 0; i <= 2; i++){
                    pose.pose.position.x = Traj_path.poses[std::min(pose_count+i, max_count)].pose.position.x;
                    pose.pose.position.y = Traj_path.poses[std::min(pose_count+i, max_count)].pose.position.y;
                    pose.pose.position.z = Traj_path.poses[std::min(pose_count+i, max_count)].pose.position.z;
                    pose.pose.orientation.x = Traj_path.poses[std::min(pose_count+i, max_count)].pose.orientation.x;
                    pose.pose.orientation.y = Traj_path.poses[std::min(pose_count+i, max_count)].pose.orientation.y;
                    pose.pose.orientation.z = Traj_path.poses[std::min(pose_count+i, max_count)].pose.orientation.z;
                    pose.pose.orientation.w = Traj_path.poses[std::min(pose_count+i, max_count)].pose.orientation.w;
                    ref_path.poses.push_back(pose);
                } 
                pose_count = std::min(pose_count + 1, max_count);                 
            }

            ref_path_pub_.publish(ref_path);

            // for(int i = 0; i <= 0; i++){
            //     //变换到局部坐标系
            //     dx = ref_path.poses[i+ahead_length].pose.position.x - xr(0, 0);
            //     // std::cout << "ref = " << ref_path.poses[i].pose.position.x << " odom x = " << xr(0, 0) << std::endl;
            //     dy = ref_path.poses[i+ahead_length].pose.position.y - xr(1, 0);
            //     xdt(i * control_state, 0) = dx * cos(xr(2, 0)) + dy * sin(xr(2, 0));
            //     xdt(i * control_state + 1, 0) = - dx * sin(xr(2, 0)) + dy * cos(xr(2, 0));
            //     xdt(i * control_state + 2, 0) = ref_path.poses[i+ahead_length].pose.orientation.z - xr(2, 0);
            //     while(xdt(i * control_state + 2, 0) > 3.1415927){
            //         xdt(i * control_state + 2, 0) = xdt(i*control_state+2, 0) - 2 * pi;
            //     }
            //     while(xdt(i * control_state + 2, 0) < -3.1415927){
            //         xdt(i * control_state + 2, 0) = xdt(i*control_state+2, 0) + 2 * pi;
            //     }

            //     xdt(i * control_state + 3, 0) = ref_path.poses[i].pose.orientation.x - (synchro_type==0 ? vel_model_x : xr(3, 0)); // dx error vel_model_x
            //     if(filter_type==1){
            //         rowd = rowd + 0.7*(ref_path.poses[i].pose.orientation.y - rowd) * Ts;
            //         xdt(i * control_state + 4, 0) = rowd - (synchro_type==0 ? roll_model_y : roll);//xr(5, 0); //roll error
            //     }else{
            //         xdt(i * control_state + 4, 0) = ref_path.poses[i].pose.orientation.y -0.0 - (synchro_type==0 ? roll_model_y : roll);
            //     }
                
            //     ddxd = ref_path.poses[i].pose.position.z;
            //     if ((now_time.toSec() - start_time.toSec()) > v_8/a_8 && tra_num == 4){
            //         ddrowd = (ref_path.poses[i+1].pose.orientation.y - 2*ref_path.poses[i].pose.orientation.y + last_desired_roll) / Ts / Ts;
            //         drowd = (ref_path.poses[i+1].pose.orientation.y - ref_path.poses[i].pose.orientation.y) / Ts; 
            //         last_desired_roll = ref_path.poses[i].pose.orientation.y;
            //     }else{
            //         ddrowd = ref_path.poses[i].pose.orientation.w;
            //         drowd = 0;
            //     }
                
            // }

            // if(pre_time<2.0){
            //     Cmd_vel.linear.x = ref_path.poses[0].pose.orientation.x;
            //     Cmd_vel.angular.x = ref_path.poses[0].pose.orientation.y;
            // }else{
            //     double dx_des = v_8 * cos((pre_time - 2 - v_8/a_8) * 2*v_8/l_8) + PID_X.kp * (ref_path.poses[0].pose.position.x - xr(0, 0));
            //     double dy_des = v_8 * sin(v_8/l_8 * (pre_time - 2 - v_8/a_8)) + PID_Y.kp * (ref_path.poses[0].pose.position.y - xr(1, 0));

            //     Cmd_vel.linear.x = std::min(sqrt(dx_des*dx_des + dy_des*dy_des), 1.2);
            //     double yaw_des = atan(dy_des / dx_des);
            //     if(dx_des < 0){
            //         yaw_des += pi;
            //     }else if(yaw_des > pi){
            //         yaw_des -= 2*pi;
            //     }

            //     if(xr(3, 0) < 0.2){
            //         Cmd_vel.angular.x = ref_path.poses[0].pose.orientation.y;
            //     }else{
            //         Cmd_vel.angular.x = atan(Cmd_vel.linear.x*tan(ref_path.poses[0].pose.orientation.y)/xr(3,0) - 0.3/xr(3,0)*PID_yaw.kp*(yaw_des-xr(2,0)));
            //     }
            //     Cmd_vel.angular.x = std::min(std::max(Cmd_vel.angular.x, -0.3), 0.3);
            // }

            if(pre_time > 3 && (traj_receive_flag ==0 || tra_num < 8)){
                rolld_cal = atan(r*(ref_path.poses[0].pose.orientation.x*ref_path.poses[0].pose.orientation.w - ref_path.poses[0].pose.orientation.y*ref_path.poses[0].pose.orientation.z)
                                /pow(ref_path.poses[0].pose.orientation.x*ref_path.poses[0].pose.orientation.x+ref_path.poses[0].pose.orientation.y*ref_path.poses[0].pose.orientation.y, 1.5));
                R_cal = pow(ref_path.poses[0].pose.orientation.x*ref_path.poses[0].pose.orientation.x+ref_path.poses[0].pose.orientation.y*ref_path.poses[0].pose.orientation.y, 1.5)
                            /(ref_path.poses[0].pose.orientation.x*ref_path.poses[0].pose.orientation.w - ref_path.poses[0].pose.orientation.y*ref_path.poses[0].pose.orientation.z);
                omiga_cal = (ref_path.poses[0].pose.orientation.x*ref_path.poses[0].pose.orientation.w - ref_path.poses[0].pose.orientation.y*ref_path.poses[0].pose.orientation.z)
                                /(ref_path.poses[0].pose.orientation.x*ref_path.poses[0].pose.orientation.x+ref_path.poses[0].pose.orientation.y*ref_path.poses[0].pose.orientation.y);
                
                double dx_des = (4*ref_path.poses[1].pose.position.x - 3*ref_path.poses[0].pose.position.x - ref_path.poses[2].pose.position.x) * 25.0;
                double dy_des = (4*ref_path.poses[1].pose.position.y - 3*ref_path.poses[0].pose.position.y - ref_path.poses[2].pose.position.y) * 25.0;
                if(tra_num ==8){
                    dx_des = ref_path.poses[0].pose.orientation.x;
                    dy_des = ref_path.poses[0].pose.orientation.y;
                }
                dx_des += PID_X.kp * (ref_path.poses[0].pose.position.x - xr(0, 0));
                dy_des += PID_Y.kp * (ref_path.poses[0].pose.position.y - xr(1, 0));

                Cmd_vel.linear.x = std::min(sqrt(dx_des*dx_des + dy_des*dy_des), 1.2);
                Cmd_vel.linear.y = dx_des;
                Cmd_vel.linear.z = dy_des;
                double yaw_des = atan(dy_des / dx_des);
                if(dx_des < 0){
                    yaw_des += pi;
                }
                if(yaw_des > pi){
                    yaw_des -= 2*pi;
                }

                // double dyaw_des = (3*yaw_des - 4*yaw_des_last + yaw_des_last2)* 25.0 + PID_yaw.kp*(yaw_des-xr(2,0));
                // yaw_des_last2 = yaw_des_last;
                // yaw_des_last = yaw_des;
                double e_yaw = yaw_des-xr(2,0);
                if(e_yaw > pi){
                    e_yaw -= 2*pi;
                }else if(e_yaw < -pi){
                    e_yaw += 2*pi;
                }else{
                    e_yaw = e_yaw;
                }
                double dyaw_des = -1*ref_path.poses[0].pose.orientation.x*tan(ref_path.poses[0].pose.orientation.y)/0.3 + PID_yaw.kp*e_yaw;
                if(tra_num == 8){
                    dyaw_des = (4*ref_path.poses[1].pose.position.z - 3*ref_path.poses[0].pose.position.z - ref_path.poses[2].pose.position.z)*25.0 + PID_yaw.kp*e_yaw;
                }
                // if(abs(yaw_des-xr(2,0))>=pi/4){
                //     dyaw_des = (4*ref_path.poses[1].pose.position.z - 3*ref_path.poses[0].pose.position.z - ref_path.poses[2].pose.position.z)*25.0;
                // }
                // double dyaw_des = (yaw_des - yaw_des_store[0]) *10.0;
                // for(int k = 0; k < 4; k++){
                //     yaw_des_store[k] = yaw_des_store[k+1];
                // }
                // yaw_des_store[4] = yaw_des;
                // dyaw_des += PID_yaw.kp*(yaw_des-xr(2,0));
                dyaw_des = std::min(std::max(dyaw_des, -tan(0.3)*xr(3,0)/0.3), tan(0.3)*xr(3,0)/0.3);

                // if(abs(yaw_des) > pi - 5.0*pi/180.0 || abs(xr(2,0)) > pi - 5.0*pi/180.0){
                //         dyaw_des = std::min(std::max(dyaw_des, -0.3), 0.3);
                //     }

                if(xr(3, 0) < 0.3){
                    Cmd_vel.angular.x = ref_path.poses[0].pose.orientation.y;
                    if(tra_num == 8){
                        Cmd_vel.angular.x = 0.0;//rolld_cal; //
                    }
                }else{
                    Cmd_vel.angular.x = -atan(dyaw_des*0.3/xr(3,0));
                    // Cmd_vel.angular.x = -atan(dyaw_des*0.3/Cmd_vel.linear.x);
                }
                // if(abs(yaw_des) > pi - 5.0*pi/180.0){
                //     Cmd_vel.angular.x = 0.05*yaw_des/abs(yaw_des);
                // }
                Cmd_vel.angular.x = std::min(std::max(Cmd_vel.angular.x, -0.3), 0.3);
                Cmd_vel.angular.y = yaw_des;
                Cmd_vel.angular.z = dyaw_des;
                cmd_pub_.publish(Cmd_vel);
            }
            // for(int i=0; i<7; i++){
            //     vel_model_x_record[i]=vel_model_x_record[i+1];
            // }
            // vel_model_x_record[7]=xr(3,0);

            /*
            xr(0, 0)：机器人位置的全局x坐标
            xr(1, 0)：机器人位置的全局y坐标
            xr(2, 0)：机器人的yaw角 
            xr(3, 0)：机器人当前时刻的速度
            xr(4, 0)：机器人上一时刻的速度
            xr(5, 0)：机器人当前时刻的roll角
            xr(6, 0)：机器人上一时刻的roll角
            */
            if((control_type == 2 || control_type == 3 || control_type == 5) && now_time.toSec() - start_time.toSec() > 1.99 && (traj_receive_flag ==0 || tra_num < 8)){
                //input trajectory output torque command, using incremental nonlinear dynamic inversion

                // double A_0_0 = I_fy + I_py + 2*m_p * l * l;
                // double A_0_1 = m_p * l * cos(alpha);
                // double A_1_0 = m_p * r * l * cos(alpha);
                // double A_1_1 = (m_s + m_f + m_p) * r + I_sy / r;
                // double B_0_0 = I_px + 2*m_p * l * l;
                // double B_0_1 = m_p * r * l * cos(beta);
                // double B_1_0 = m_p * r * l * cos(beta);
                // double B_1_1 = (m_s + m_f + m_p) * r * r + I_sx + I_fx;

                // double M_0_0 = 1 * (A_0_0 + A_1_0) / (A_0_0*A_1_1 - A_0_1*A_1_0);//60.0 / A_1_1;    100
                // double M_1_1 = 1 * (-B_0_0 - B_1_0) / (B_0_0*B_1_1 - B_0_1*B_1_0);//-1.0 / B_1_1;    40

                // acc_main.sensor_value = xr(3, 0);
                // acc_main.sensor_derivate = (acc_main.sensor_value - xr(4, 0)) / Ts/5;
                // acc_main.last_sensor_value2 = acc_main.last_sensor_value;
                // acc_main.last_sensor_value = acc_main.sensor_value;
                // acc_main.derivate_record[10] = acc_main.sensor_derivate;
                // for (int i = 0; i < 9; i++){
                //     acc_main.derivate_record[i] = acc_main.derivate_record[i+1];
                //     acc_main.derivate_record[10] += acc_main.derivate_record[i];
                // }
                // acc_main.derivate_record[9] = acc_main.sensor_derivate;
                // acc_main.error = acc_main.sensor_derivate - acc_main.output_value - acc_main.KI * acc_main.error_int;
                // acc_main.error_int = acc_main.error_int + acc_main.KP * acc_main.error * Ts;
                // acc_main.output_value = acc_main.output_value + acc_main.error_int * Ts;
                // acc_main.output_value = acc_main.output_value * acc_main.K3;
                // acc_main.output_value = acc_main.derivate_record[10]/10;

                // acc_sub.sensor_value = -xr(7, 0)*pi/180; //dbeta; 
                // acc_sub.sensor_derivate = (3*acc_sub.sensor_value - 4*acc_sub.last_sensor_value + acc_sub.last_sensor_value2) / Ts / 2;
                // acc_sub.last_sensor_value2 = acc_sub.last_sensor_value;
                // acc_sub.last_sensor_value = acc_sub.sensor_value;
                // acc_sub.derivate_record[10] = acc_sub.sensor_derivate;
                // for (int i = 0; i < 9; i++){
                //     acc_sub.derivate_record[i] = acc_sub.derivate_record[i+1];
                //     acc_sub.derivate_record[10] += acc_sub.derivate_record[i];
                // }
                // acc_sub.derivate_record[9] = acc_sub.sensor_derivate;
                // acc_sub.error = acc_sub.sensor_derivate - acc_sub.output_value - acc_sub.KI * acc_sub.error_int;
                // acc_sub.error_int = acc_sub.error_int + acc_sub.KP * acc_sub.error * Ts;
                // acc_sub.output_value = acc_sub.output_value + acc_sub.error_int * Ts;
                // acc_sub.output_value = acc_sub.output_value * acc_sub.K3;
                // acc_sub.output_value = acc_sub.derivate_record[10]/10;        

                // PID_X.e = xdt(3, 0);
                // PID_X.output = PID_X.kp * PID_X.e;
                // PID_X.i_sum = PID_X.i_sum + PID_X.e * Ts;
                // PID_X.output = PID_X.output + PID_X.ki * PID_X.i_sum;
                // PID_X.output = PID_X.output + PID_X.kd * (PID_X.e - PID_X.last_e) / Ts;
                // PID_X.last_e = PID_X.e;

                // PID_Y.e = xdt(1, 0);
                // PID_Y.output = PID_Y.kp * PID_Y.e;
                // PID_Y.i_sum = PID_Y.i_sum + PID_Y.e * Ts;
                // PID_Y.output = PID_Y.output + PID_Y.ki * PID_Y.i_sum;
                // PID_Y.output = PID_Y.output + PID_Y.kd * (PID_Y.e - PID_Y.last_e) / Ts;
                // PID_Y.last_e = PID_Y.e;

                // PID_yaw.e = xdt(2, 0);
                // PID_yaw.output = PID_yaw.kp * PID_yaw.e;
                // PID_yaw.i_sum = PID_yaw.i_sum + PID_yaw.e * Ts;
                // PID_yaw.output = PID_yaw.output + PID_yaw.ki * PID_yaw.i_sum;
                // PID_yaw.output = PID_yaw.output + PID_yaw.kd * (PID_yaw.e - PID_yaw.last_e) / Ts;
                // PID_yaw.last_e = PID_yaw.e;

                // if(roll_control_type == 1){
                //     PID_ROLL.e = xdt(4, 0);
                // }else{
                //     PID_ROLL.e = xdt(4, 0) + std::max(std::min(PID_Y.output, 0.1), -0.1);
                // }               
                // PID_ROLL.output = PID_ROLL.kp * PID_ROLL.e;
                // PID_ROLL.i_sum = PID_ROLL.i_sum + PID_ROLL.e * Ts;
                // PID_ROLL.output = PID_ROLL.output + PID_ROLL.ki * PID_ROLL.i_sum;
                // // PID_ROLL.output = PID_ROLL.output + PID_ROLL.kd * (PID_ROLL.e - PID_ROLL.last_e) / Ts;
                // PID_ROLL.output = PID_ROLL.output + PID_ROLL.kd * (drowd - (synchro_type==0 ? vel_model_y : -1*xr(7, 0)*pi/180)) ;
                // PID_ROLL.last_e = PID_ROLL.e;
                // PID_ROLL.output_filtered = 0.15 * PID_ROLL.output + 0.85 * PID_ROLL.output_filtered;

                // tx = ddxd + PID_X.output;
                // if(roll_control_type == 1){
                //     // ty = ddrowd + PID_ROLL.output + PID_Y.output + PID_yaw.output;
                //     ty = abs(ddrowd + PID_ROLL.output) > 3 ? 0 : (ddrowd + PID_ROLL.output);
                // }else if(roll_control_type == 2){
                //     if (pre_time >= 10 && pre_time < 10.5){
                //         ty = 0.5;
                //     }else if (pre_time >= 10.5 && pre_time < 11){
                //         ty = -0.5;
                //     }else{
                //         ty = 0;
                //     }
                // }else if(roll_control_type == 3){
                //     if (pre_time >= 5){
                //         ty = 1*sin(4*pi*(pre_time - 5));
                //     }else{
                //         ty = 0;
                //     }
                // }else{               
                //     ty = ddrowd + PID_ROLL.output;
                // }

                // ESO_error = roll - z1;
                // dz1 = z2 + ESO_gain1 * ESO_error;
                // dz2 = z3 + ty + ESO_gain2 * (roll - z1);
                // dz3 = ESO_gain3 * (roll - z1);
                // z1 = z1 + z2*Ts + z3*Ts*Ts/2 + (ESO_gain1*Ts + ESO_gain2*Ts*Ts/2 + ESO_gain3*Ts*Ts*Ts/6)*ESO_error + Ts*Ts/2*ty;
                // z2 = z2 + z3*Ts + (ESO_gain2*Ts + ESO_gain3*Ts*Ts/2)*ESO_error + Ts*ty;
                // z3 = z3 + (ESO_gain3*Ts)*ESO_error;
                
                // dtorque_x = 7*(tx - (synchro_type==0 ? acc_model_x : acc_main.output_value) );// / M_0_0;acc_main.output_value
                // dtorque_y = -4.5*(ty - (synchro_type==0 ? acc_model_y : acc_sub.output_value) );// dtorque_y = (ty - acc_sub.output_value) / M_1_1;  acc_sub.output_value

                // if (dtorque_y >=- 0.04 && dtorque_y <= 0.04){
                //     dtorque_y = 0;
                // }

                // if (synchro_type == 0){
                //     input_torque_x = std::max(std::min(input_torque_x + dtorque_x, max_torque_x), -max_torque_x);
                //     input_torque_y = std::max(std::min(input_torque_y + dtorque_y, max_torque_y), -max_torque_y);
                // }else if (synchro_type == 1){
                //     input_torque_x = std::max(std::min(torque_x_real + dtorque_x, max_torque_x), -max_torque_x); //input_torque_x
                //     input_torque_y = std::max(std::min(input_torque_y_record[0] + dtorque_y, max_torque_y), -max_torque_y);
                //     for(int i = 0; i < time_delay_y-1; i++){
                //         input_torque_y_record[i] = input_torque_y_record[i+1];                     
                //     }
                //     input_torque_y_record[time_delay_y-1] = input_torque_y;
                // }else if (synchro_type == 2){
                //     input_torque_x = std::max(std::min(input_torque_x_record[0] + dtorque_x, max_torque_x), -max_torque_x);
                //     input_torque_y = std::max(std::min(input_torque_y_record[0] + dtorque_y, max_torque_y), -max_torque_y);
                //     for(int i = 0; i < time_delay_x-1; i++){
                //         input_torque_x_record[i] = input_torque_x_record[i+1];                    
                //     }
                //     input_torque_x_record[time_delay_x-1] = input_torque_x;
                //     for(int i = 0; i < time_delay_y-1; i++){
                //         input_torque_y_record[i] = input_torque_y_record[i+1];                    
                //     }                   
                //     input_torque_y_record[time_delay_y-1] = input_torque_y;   
                // } 

                // if (vel_model_x <= 0.1){
                //     acc_model_x = std::max((input_torque_x - f_x_sta - k_model_x*vel_model_x) / m_model_x, 0.0);
                // }else if(vel_model_x >= 0.4){
                //     acc_model_x = (input_torque_x - f_x_kin - k_model_x*vel_model_x) / m_model_x;
                // }else{
                //     acc_model_x = (input_torque_x - (f_x_sta+(vel_model_x-0.1)/0.3*(f_x_kin-f_x_sta)) - k_model_x*vel_model_x) / m_model_x;
                // }
                // vel_model_x += acc_model_x * Ts;

                // if(roll_model_y >0.00){
                //     acc_model_y = (input_torque_y - M_model_y*xr(3, 0)*xr(3, 0)*tan(roll_model_y) - k_model_y_l*sin(roll_model_y-0.1)) / m_model_y;
                // }else{
                //     acc_model_y = (input_torque_y - M_model_y*xr(3, 0)*xr(3, 0)*tan(roll_model_y) - k_model_y_l*sin(roll_model_y-0.00)) / m_model_y;
                // }  
                // acc_model_y = (input_torque_y - M_model_y*vel_model_x*vel_model_x*tan(roll_model_y) - k_model_y_l*sin(roll_model_y-0.035)) / m_model_y;
                // acc_model_y = (input_torque_y - M_model_y*xr(3, 0)*xr(3, 0)*tan(roll) - k_model_y_l*sin(roll-0.035)) / m_model_y;             
                // vel_model_y += acc_model_y * Ts;
                // roll_model_y += vel_model_y * Ts;

                // if (pre_time > 6){
                //     input_torque_y = 4;
                // }else{
                //     input_torque_y = 0;
                // }

                // torque_x_average = 0;
                // torque_y_average = 0; 
                // for (int i = 10; i < time_delay_x; i++){
                //     torque_x_average += input_torque_x_record[i];
                // }
                // for (int i = 10; i < time_delay_y; i++){
                //     torque_y_average += input_torque_y_record[i];
                // }
                // torque_y_average /= 10; 
                // torque_x_average /= 10;  

                velocity.pose.position.x = roll; //roll angle
                velocity.pose.position.y = beta;
                // velocity.pose.position.z = input_torque_y;
                // velocity.pose.orientation.x = dtorque_y;
                // if(filter_type == 1){
                //     if(roll_control_type == 1){
                //         velocity.pose.orientation.y = rowd;
                //     }else{
                //         velocity.pose.orientation.y = rowd + std::max(std::min(PID_Y.output, 0.1), -0.1);;
                //     }                  
                // }else{
                //     if(roll_control_type == 1){
                //         velocity.pose.orientation.y = ref_path.poses[0].pose.orientation.y;
                //     }else{
                //         velocity.pose.orientation.y = ref_path.poses[0].pose.orientation.y + std::max(std::min(PID_Y.output, 0.1), -0.1);;
                //     }
                    
                // }
                velocity.pose.orientation.z = xr(0, 0);
                velocity.pose.orientation.w = acc_sub.output_value;

                velocity_record.poses.push_back(velocity);

                velocity.pose.position.x = rolld_cal; //input_torque_y_record[0];
                velocity.pose.position.y = R_cal; //ty;
                velocity.pose.position.z = PID_ROLL.output;
                velocity.pose.orientation.x = xr(1, 0);
                velocity.pose.orientation.y = omiga_cal; //input_torque_x;
                velocity.pose.orientation.z = ref_path.poses[0].pose.orientation.x;
                velocity.pose.orientation.w = xr(3, 0);

                velocity_record.poses.push_back(velocity);

                velocity.pose.position.x = xr(2, 0);
                velocity.pose.position.y = -xr(7, 0)*pi/180;
                velocity.pose.position.z = ref_path.poses[0].pose.orientation.z;
                velocity.pose.orientation.x = acc_sub.sensor_derivate;
                velocity.pose.orientation.y = ref_path.poses[0].pose.position.x;
                // velocity.pose.orientation.z = torque_y_average;//PID_yaw.output;
                // velocity.pose.orientation.w = torque_x_average;//PID_Y.output;

                velocity_record.poses.push_back(velocity);

                // velocity.pose.position.x = roll_model_y;
                // velocity.pose.position.y = vel_model_y;
                // velocity.pose.position.z = acc_model_y;
                // velocity.pose.orientation.x =z3 + ty;
                // velocity.pose.orientation.y =vel_model_x;
                // velocity.pose.orientation.z =torque_x_real; //z2current
                // velocity.pose.orientation.w =acc_model_x;

                velocity_record.poses.push_back(velocity);

                velocity.pose.position.x = acc_main.sensor_derivate;
                // velocity.pose.position.y = tx;//(v_store[5]-v_store[4])*50;;
                velocity.pose.position.z = acc_main.output_value;
                velocity.pose.orientation.x =0;
                velocity.pose.orientation.y =alpha;
                velocity.pose.orientation.z =ref_path.poses[0].pose.position.y; //z2current
                // velocity.pose.orientation.w =dtorque_x;
                velocity_record.poses.push_back(velocity);
                velocity_pub.publish(velocity_record);

                // std::cout << "x in wrold = " << xr(0.0) << " y in wrold = " << xr(1, 0) <<std::endl;
                // std::cout << "yaw from odom= " << xr(2, 0) << " yaw from imu= " << yaw << " yaw from imu2= "<< yaw1 << " dx = " << dx << " dy = " << dy << std::endl;
                // std::cout << "eX = " << xdt(0, 0) << " eY = " << xdt(1, 0) << " eROLL = " << xdt(4, 0) << std::endl;
                // std::cout << "pid_x = " << PID_X.output << " pid_y = " << PID_Y.output << " pid_roll = " << PID_ROLL.output << std::endl;
                // std::cout << "gain_y = " << 1/M_1_1 << " bias_y = " << -acc_sub.output_value << " gain_x = " << 1/M_0_0 << " bias_x = " << -acc_main.output_value << std::endl; 
            }
            else{
                // std::cout<<"wrong control type"<<std::endl;;
            }  
            
            // if (now_time.toSec() - start_time.toSec() > -5){
            //     if(control_type == 3){
            //         ros::param::get("test_torque_x", input_torque_x);
            //     }else if(control_type == 5){
            //         ros::param::get("test_torque_y", input_torque_y);
            //     }else if(control_type == 4){              
            //         ros::param::get("test_torque_x", input_torque_x);
            //         ros::param::get("test_torque_y", input_torque_y);
            //     }
            //     if (synchro_type == 2){
            //         current.data = 1000 * (torque_x_average + x_bias) / 0.102 / 51.89;
            //     }else{
            //         current.data = 1000 * (input_torque_x + x_bias) / 0.102 / 51.89;
            //     }                
            //     // current_pub.publish(current);
            //     if (synchro_type == 1 || synchro_type == 2){
            //         current2.data = 1000 * (torque_y_average + y_bias) / 0.03 / 135.72;
            //     }else{
            //         current2.data = 1000 * (input_torque_y + y_bias) / 0.03 / 135.72;
            //     }               
            //     // current_pub2.publish(current2);
            //     std::cout << "torque_x = " << input_torque_x << " torque_y = " << input_torque_y <<std::endl;  
            //     std::cout << "roll = " << roll << " roll1 = " << roll1 << " beta = " << beta << std::endl;
            //     std::cout << std::endl; 
            // }
            
        }

        ros::spinOnce();
        loop_rate.sleep();
    }
    return 0;
}

// double sign(double input);

// double sign(double input){
//     return (pow(2.72, 2*input) - 1) / (pow(2.72, 2*input) + 1);
    // double C_0_0 = m_p * g * l * sin(alpha) * cos(beta) + epsilon_x * (dalpha + xr(3, 0) * cos(alpha) / r);
                // double C_1_0 = -m_p * r * l * dalpha*dalpha * sin(alpha) + epsilon_x * (dalpha * cos(alpha) + xr(3, 0) / r) + direction_x * F_fx * r;
                // double D_0_0 = m_p * g * l * cos(alpha) * sin(beta) + epsilon_y * (dbeta + roll_v[1] * cos(beta));
                // double D_1_0 = -m_p * r * l * dbeta*dbeta * sin(beta) + epsilon_y * (dbeta * cos(beta) + roll_v[1]) + direction_y * F_fy * r;
                // double N_0_0 = -(A_0_0*C_1_0 - A_1_0*C_0_0) / (A_0_0*A_1_1 - A_0_1*A_1_0);
                // double N_1_0 = -(B_0_0*D_1_0 - B_1_0*D_0_0) / (B_0_0*B_1_1 - B_0_1*B_1_0);

                                // sigular perturbation
                // z_slow_main = (input_torque_x + (tx - acc_main.output_value) / M_0_0) / A_0_0;
                // z_fast_main = alpha / miu_main - z_slow_main;
                // dzfm.sensor_value = z_fast_main;
                // dzfm.sensor_derivate = (dzfm.sensor_value - dzfm.last_sensor_value) / Ts * sqrt(miu_main);
                // dzfm.last_sensor_value = dzfm.sensor_value;
                // dzfm.error = dzfm.sensor_derivate - dzfm.output_value - dzfm.KI * dzfm.error_int;
                // dzfm.error_int = dzfm.error_int + dzfm.KP * dzfm.error * Ts;
                // dzfm.output_value = (dzfm.output_value + dzfm.error_int * Ts) * dzfm.K3;
                // dz_fast_main = dzfm.output_value;

                // z_slow_sub = (input_torque_y + (ty - acc_sub.output_value) / M_1_1) * (B_1_1 + m_p*r*l) / (B_0_0*B_1_1 - B_0_1*B_1_0);
                // z_fast_sub = beta / miu_sub - z_slow_sub;
                // dzfs.sensor_value = z_fast_sub;
                // dzfs.sensor_derivate = (dzfs.sensor_value - dzfs.last_sensor_value) / Ts * sqrt(miu_sub);
                // dzfs.last_sensor_value = dzfs.sensor_value;
                // dzfs.error = dzfs.sensor_derivate - dzfs.output_value - dzfs.KI * dzfs.error_int;
                // dzfs.error_int = dzfs.error_int + dzfs.KP * dzfs.error * Ts;
                // dzfs.output_value = (dzfs.output_value + dzfs.error_int * Ts) * dzfs.K3;
                // dz_fast_sub = dzfs.output_value;

                // double k1_main = (1.0 - b_main) / Jm;
                // double k2_main = - a_main / Jm;
                // tx_fast = miu_main * (k1_main * z_fast_main + k2_main * dz_fast_main);

                // double k1_sub = (1.0 - b_sub) / Js;
                // double k2_sub = - a_sub / Js;
                // ty_fast = miu_sub * (k1_sub * z_fast_sub + k2_sub * dz_fast_sub);

//                 const double miu_main = (I_fy + I_py + 2*m_p * l * l) / (15.905 * 9.8 * 0.215);
// const double miu_sub = 0.0416;//(I_px + 2*m_p * l * l) / (15.905 * 9.8 * 0.215);
// const double Jm = -((m_s + m_f + m_p) * r + I_sy / r) / (I_fy + I_py + 2*m_p * l * l);
// const double Js = -((m_s + m_f + m_p) * r*r + I_sx + I_fx + m_p * r * l) / (m_p * r * l + I_px + 2*m_p * l * l);//-((m_s + m_f + m_p) * r*r + I_sx + I_fx) / (I_px + 2*m_p * l * l);
                // if(pre_time >= 10.0){
                //     input_torque_y = 6.0;
                // }
                    // double z_slow_main, z_slow_sub, z_fast_main, z_fast_sub, dz_fast_main, dz_fast_sub;
    // double tx_fast, ty_fast;
    // double a_main, b_main, a_sub, b_sub; #These parameters lack ros::param::get#
    // else if (synchro_type == 3){
    //                 input_torque_x = std::max(std::min(input_torque_x + dtorque_x, max_torque_x), -max_torque_x);
    //                 input_torque_y = std::max(std::min(input_torque_y_filter + dtorque_y, max_torque_y), -max_torque_y);
    //                 input_torque_y_filter = pow(2.7183, -2*Ts)*input_torque_y_filter + (1 - pow(2.7183, -2*Ts))*input_torque_y;
    //             }
// }