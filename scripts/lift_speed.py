"""Between Nav2 and the robot: /cmd_vel_nav -> /cmd_vel. Started by launch/nav.launch.py.
The walking policy doesn't step properly when told to go or turn too slowly: at 0.2 m/s or 0.2 rad/s it stands, and at 0.3 rad/s, with its feet
badly placed after a stop, it once tipped over without taking a step (1 Jan). Nav2 starts and arrives with such small commands and would stand there for ever. So they are made larger, in the same direction."""
import math

WALK, TURN, NOTHING = 0.30, 0.40, 0.08          # slowest walk (m/s) and turn (rad/s) the policy obeys; below this part of them it is meant as "stand"


def lift(vx, vy, turn):
    size = max(math.hypot(vx, vy) / WALK, abs(turn) / TURN)
    if size >= 1:
        return vx, vy, turn
    return (0.0, 0.0, 0.0) if size < NOTHING else (vx / size, vy / size, turn / size)


def main():
    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.executors import ExternalShutdownException
    rclpy.init()
    node = rclpy.create_node("lift_speed")
    out = node.create_publisher(Twist, "cmd_vel", 1)

    def on_cmd(m):
        m.linear.x, m.linear.y, m.angular.z = lift(m.linear.x, m.linear.y, m.angular.z)
        out.publish(m)

    node.create_subscription(Twist, "cmd_vel_nav", on_cmd, 1)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
