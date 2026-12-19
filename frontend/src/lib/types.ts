export type Point = {
  x: number;
  y: number;
};

export type BoundingBox = {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
};

export type ZoneDefinition = {
  zone_id: string;
  name: string;
  kind: "intrusion" | "counting_line";
  points: Point[];
  color: string;
};

export type SequenceSummary = {
  sequence_id: string;
  name: string;
  description: string;
  frame_count: number;
  width: number;
  height: number;
  fps: number;
  source: "synthetic" | "upload";
  default_zones: ZoneDefinition[];
};

export type TrackerConfig = {
  confidence_threshold: number;
  iou_threshold: number;
  max_age: number;
  min_hits: number;
  show_trails: boolean;
  show_zones: boolean;
  show_labels: boolean;
  zones: ZoneDefinition[] | null;
};

export type TrackOut = {
  track_id: number;
  bbox: BoundingBox;
  class_name: string;
  confidence: number;
  age: number;
  hits: number;
  dwell_frames: number;
  dwell_seconds: number;
  speed_px: number;
  velocity: Point;
  trail: Point[];
  in_zone_ids: string[];
};

export type FrameTelemetry = {
  frame_index: number;
  detection_count: number;
  track_count: number;
  mean_confidence: number;
  inference_ms: number;
  tracking_ms: number;
  render_ms: number;
  fps: number;
  id_switches: number;
  intrusion_count: number;
  line_crossings: number;
  class_distribution: Record<string, number>;
};

export type ZoneEvent = {
  zone_id: string;
  zone_name: string;
  kind: "intrusion" | "counting_line";
  track_id: number;
  class_name: string;
  frame_index: number;
};

export type SessionState = {
  session_id: string;
  sequence_id: string;
  frame_index: number;
  frame_count: number;
  width: number;
  height: number;
  fps: number;
  playing: boolean;
  config: TrackerConfig;
  telemetry: FrameTelemetry;
  tracks: TrackOut[];
  events: ZoneEvent[];
};

export type TrackAnalytics = {
  track_id: number;
  class_name: string;
  first_frame: number;
  last_frame: number;
  dwell_frames: number;
  dwell_seconds: number;
  mean_speed_px: number;
  max_speed_px: number;
  mean_confidence: number;
  path_length_px: number;
  last_velocity: Point;
  zone_visits: string[];
};

export type SessionAnalytics = {
  session_id: string;
  sequence_id: string;
  frame_index: number;
  frame_count: number;
  unique_tracks: number;
  active_tracks: number;
  id_switches: number;
  total_intrusions: number;
  total_line_crossings: number;
  mean_fps: number;
  mean_confidence: number;
  class_distribution: Record<string, number>;
  fps_history: number[];
  confidence_history: number[];
  tracks: TrackAnalytics[];
  recent_events: ZoneEvent[];
};
