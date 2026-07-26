#!/usr/bin/env python3
"""
CLI client for the marker_search action.

Usage once running:
  <number>  -> send a new goal to search for that marker id
              (if a search is already active, it gets preempted -
              the server aborts it and starts fresh with your new id)
  c         -> cancel the current search
  q         -> quit

Runs the executor in a background thread so input() doesn't block
feedback/result callbacks - same pattern as your manual_nav.py used
with client.loop_start() for MQTT, just the rclpy equivalent.
"""
import threading
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor

from cde3310_interfaces.action import MarkerSearch


class MarkerSearchClient(Node):
    def __init__(self):
        super().__init__('marker_search_client')
        self._client = ActionClient(self, MarkerSearch, 'marker_search')
        self._current_goal_handle = None

    def send_goal(self, marker_id):
        if not self._client.wait_for_server(timeout_sec=2.0):
            self.get_logger().error('Action server not available.')
            return

        goal_msg = MarkerSearch.Goal()
        goal_msg.marker_id = marker_id

        self.get_logger().info(f'Sending goal: search for marker {marker_id}')
        send_future = self._client.send_goal_async(
            goal_msg, feedback_callback=self.feedback_callback)
        send_future.add_done_callback(self.goal_response_callback)

    def goal_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().warn('Goal rejected.')
            return
        self._current_goal_handle = goal_handle
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self.result_callback)

    def feedback_callback(self, feedback_msg):
        fb = feedback_msg.feedback
        self.get_logger().info(f'[feedback] {fb.status} (frames processed: {fb.frames_processed})')

    def result_callback(self, future):
        result = future.result().result
        self.get_logger().info(
            f'[result] success={result.success} detected_id={result.detected_id} msg="{result.message}"'
        )
        self._current_goal_handle = None

    def cancel_current(self):
        if self._current_goal_handle is None:
            self.get_logger().info('No active goal to cancel.')
            return
        self.get_logger().info('Cancelling current goal...')
        self._current_goal_handle.cancel_goal_async()


def main():
    rclpy.init()
    node = MarkerSearchClient()

    executor = MultiThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    print("Enter a marker id to search for, 'c' to cancel, 'q' to quit.")
    try:
        while True:
            cmd = input('> ').strip().lower()
            if cmd == 'q':
                break
            elif cmd == 'c':
                node.cancel_current()
            elif cmd.isdigit():
                node.send_goal(int(cmd))
            else:
                print("Invalid input. Enter a number, 'c', or 'q'.")
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
