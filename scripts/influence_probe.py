# Inside the container: record influence scores and observation rate. argv: out.jsonl
import sys,json,rclpy
from rclpy.node import Node
from lane_memory_msgs.msg import LaneInfluence,LaneSegmentArray
rclpy.init(); n=Node('infprobe'); f=open(sys.argv[1],'w'); seg={}
def s(m):
    for x in m.segments: seg[x.id]=(x.side,round((x.start.x+x.end.x)/2,2),round((x.start.y+x.end.y)/2,2),round(x.existence_prob,2))
def i(m):
    f.write(json.dumps({'t':m.header.stamp.sec+m.header.stamp.nanosec/1e9,'ok':m.valid,'ms':round(m.compute_ms,2),'v':[(*seg.get(k,(-1,0,0,0)),round(a,4),round(b,4),round(c,4)) for k,a,b,c in zip(m.segment_ids,m.influence_removed,m.influence_added,m.influence_future)]})+'\n'); f.flush()
def o(m): f.write(json.dumps({'obs':m.header.stamp.sec+m.header.stamp.nanosec/1e9,'n':len(m.segments)})+'\n'); f.flush()
n.create_subscription(LaneSegmentArray,'/lane_memory/segments',s,10); n.create_subscription(LaneInfluence,'/lane_memory/influence',i,10); n.create_subscription(LaneSegmentArray,'/perception/lane_observations',o,10)
rclpy.spin(n)
