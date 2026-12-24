// Real HDFS test-period sessions for the Score logs page.
// `normal` is one complete normal session (the API answers: no alert).
// `withError` is the same session with one write-failure line added (served model, seed 6:
// no alert, score -6.06 against a line of -1.59; seed 1 did raise one).

export const normal = [
  "081111 075650 23691 INFO dfs.DataNode$DataXceiver: Receiving block blk_2197164391985101107 src: /10.251.126.227:53622 dest: /10.251.126.227:50010",
  "081111 075650 23815 INFO dfs.DataNode$DataXceiver: Receiving block blk_2197164391985101107 src: /10.251.126.227:37306 dest: /10.251.126.227:50010",
  "081111 075650 23918 INFO dfs.DataNode$DataXceiver: Receiving block blk_2197164391985101107 src: /10.251.215.192:36555 dest: /10.251.215.192:50010",
  "081111 075650 29 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /user/root/rand7/_temporary/_task_200811101024_0014_m_000027_0/part-00027. blk_2197164391985101107",
  "081111 075725 23816 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_2197164391985101107 terminating",
  "081111 075725 23816 INFO dfs.DataNode$PacketResponder: Received block blk_2197164391985101107 of size 67108864 from /10.251.126.227",
  "081111 075725 23919 INFO dfs.DataNode$PacketResponder: PacketResponder 0 for block blk_2197164391985101107 terminating",
  "081111 075725 23919 INFO dfs.DataNode$PacketResponder: Received block blk_2197164391985101107 of size 67108864 from /10.251.215.192",
  "081111 075725 32 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.251.122.79:50010 is added to blk_2197164391985101107 size 67108864",
  "081111 075725 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.251.215.192:50010 is added to blk_2197164391985101107 size 67108864",
  "081111 075726 23692 INFO dfs.DataNode$PacketResponder: PacketResponder 2 for block blk_2197164391985101107 terminating",
  "081111 075726 23692 INFO dfs.DataNode$PacketResponder: Received block blk_2197164391985101107 of size 67108864 from /10.251.126.227",
  "081111 075726 34 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.251.126.227:50010 is added to blk_2197164391985101107 size 67108864"
]

export const withError = [
  "081111 075650 23691 INFO dfs.DataNode$DataXceiver: Receiving block blk_2197164391985101107 src: /10.251.126.227:53622 dest: /10.251.126.227:50010",
  "081111 075650 23815 INFO dfs.DataNode$DataXceiver: Receiving block blk_2197164391985101107 src: /10.251.126.227:37306 dest: /10.251.126.227:50010",
  "081111 075650 23918 INFO dfs.DataNode$DataXceiver: Receiving block blk_2197164391985101107 src: /10.251.215.192:36555 dest: /10.251.215.192:50010",
  "081111 075650 29 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /user/root/rand7/_temporary/_task_200811101024_0014_m_000027_0/part-00027. blk_2197164391985101107",
  "081111 075725 23816 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_2197164391985101107 terminating",
  "081111 075650 23918 WARN dfs.DataNode$DataXceiver: writeBlock blk_2197164391985101107 received exception java.io.IOException: Could not read from stream",
  "081111 075725 23816 INFO dfs.DataNode$PacketResponder: Received block blk_2197164391985101107 of size 67108864 from /10.251.126.227",
  "081111 075725 23919 INFO dfs.DataNode$PacketResponder: PacketResponder 0 for block blk_2197164391985101107 terminating",
  "081111 075725 23919 INFO dfs.DataNode$PacketResponder: Received block blk_2197164391985101107 of size 67108864 from /10.251.215.192",
  "081111 075725 32 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.251.122.79:50010 is added to blk_2197164391985101107 size 67108864",
  "081111 075725 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.251.215.192:50010 is added to blk_2197164391985101107 size 67108864",
  "081111 075726 23692 INFO dfs.DataNode$PacketResponder: PacketResponder 2 for block blk_2197164391985101107 terminating",
  "081111 075726 23692 INFO dfs.DataNode$PacketResponder: Received block blk_2197164391985101107 of size 67108864 from /10.251.126.227",
  "081111 075726 34 INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: 10.251.126.227:50010 is added to blk_2197164391985101107 size 67108864"
]
