# Design Document: Matis-Vayu Air Quality Monitoring Platform

## Overview

Matis-Vayu is a distributed air quality monitoring system that leverages computer vision and AI to transform existing urban cameras into virtual pollution sensors. The system employs a multi-layered architecture combining edge processing, AWS cloud intelligence services, and user-facing applications to provide hyper-local air quality data with sub-100m resolution.

The core innovation lies in using optical density analysis based on the Beer-Lambert law to estimate particulate matter concentrations from video feeds, enhanced by Graph Neural Network fusion with satellite Aerosol Optical Depth (AOD) data. The system leverages **Amazon Bedrock** for advanced AI model hosting and inference, and **Amazon Q** for intelligent system monitoring, troubleshooting, and optimization. This AWS-native approach enables city-wide air quality monitoring without deploying additional physical sensors while providing enterprise-grade scalability and reliability.

## Architecture

The system follows a four-layer AWS-native architecture designed for scalability, privacy, and real-time performance:

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           USERS & EXTERNAL DATA                                │
├─────────────────┬─────────────────┬─────────────────┬─────────────────────────┤
│   Mobile Users  │   Web Users     │   API Users     │   Satellite AOD Data    │
└─────────────────┴─────────────────┴─────────────────┴─────────────────────────┘
                           │                 │                     │
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              EDGE LAYER                                        │
├─────────────────────────────────┬───────────────────────────────────────────────┤
│        Urban Cameras            │         AWS IoT Greengrass                   │
│   (CCTV, Traffic, Dashcam)      │      Edge Processing & Management            │
└─────────────────────────────────┴───────────────────────────────────────────────┘
                           │
┌─────────────────────────────────────────────────────────────────────────────────┐
│                        COMMUNICATION & API LAYER                               │
├─────────────────┬─────────────────┬─────────────────┬─────────────────────────┤
│   AWS IoT Core  │   API Gateway   │   AWS AppSync   │   SQS/SNS Messaging     │
│   Device Comm   │   Rate Limiting │   Real-time     │   Notifications         │
└─────────────────┴─────────────────┴─────────────────┴─────────────────────────┘
                           │
┌─────────────────────────────────────────────────────────────────────────────────┐
│                         CLOUD INTELLIGENCE LAYER                               │
├─────────────────┬─────────────────┬─────────────────┬─────────────────────────┤
│ Amazon Bedrock  │   Amazon Q      │  SageMaker      │   Lambda Functions      │
│ Vision Models   │ Intelligent     │  Model Training │   Data Processing       │
│ GNN Fusion      │ Monitoring      │  Pipeline       │   Heatmap Generation    │
└─────────────────┴─────────────────┴─────────────────┴─────────────────────────┘
                           │
┌─────────────────────────────────────────────────────────────────────────────────┐
│                            DATA STORAGE LAYER                                  │
├─────────────────┬─────────────────┬─────────────────┬─────────────────────────┤
│   Timestream    │   DynamoDB      │   RDS PostgreSQL│        S3 Storage       │
│  Time-series    │  Real-time      │  Camera Registry│   Satellite Data        │
│  Air Quality    │  Heatmap Tiles  │  API Keys       │   Model Artifacts       │
└─────────────────┴─────────────────┴─────────────────┴─────────────────────────┘
                           │
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           APPLICATION LAYER                                    │
├─────────────────┬─────────────────┬─────────────────┬─────────────────────────┤
│  Amplify Apps   │   Cognito Auth  │ Location Service│   CloudFront CDN        │
│  Mobile & Web   │  User Management│ Route Optimization│  Global Distribution   │
└─────────────────┴─────────────────┴─────────────────┴─────────────────────────┘
                           │
┌─────────────────────────────────────────────────────────────────────────────────┐
│                      MONITORING & OPERATIONS                                   │
├─────────────────┬─────────────────┬─────────────────┬─────────────────────────┤
│   CloudWatch    │     X-Ray       │  GuardDuty      │   Systems Manager       │
│  Metrics/Alarms │ Distributed     │ Threat Detection│   Parameter Store       │
│                 │ Tracing         │                 │                         │
└─────────────────┴─────────────────┴─────────────────┴─────────────────────────┘
```

### Data Flow Overview:
1. **Edge Processing**: Cameras → Greengrass → IoT Core → Lambda
2. **AI Analysis**: Lambda → Bedrock (Vision/GNN) → Enhanced Data
3. **Data Storage**: Processed Data → Timestream/DynamoDB/S3
4. **User Access**: Users → Amplify → API Gateway/AppSync → Data Services
5. **Intelligence**: Amazon Q monitors all services for optimization

### Edge Layer
- **AWS IoT Greengrass** for edge device management and deployment
- **TensorFlow Lite Vision Transformers** running on camera hardware or edge devices
- **Local preprocessing** of video frames with privacy-by-design (no raw video storage)
- **Optical density calculation** using Beer-Lambert law implementation
- **Offline operation capability** with model caching and data buffering

### Communication Layer
- **AWS IoT Core** for secure device-to-cloud communication
- **Amazon API Gateway** with built-in rate limiting and authentication
- **AWS AppSync** for real-time data streaming via GraphQL subscriptions
- **Amazon SQS/SNS** for reliable message queuing and notifications

### Cloud Intelligence Layer
- **Amazon Bedrock** hosting Vision Transformer and GNN models for inference
- **Amazon Bedrock** Claude/Titan models for intelligent data analysis and insights
- **Amazon Q** for system monitoring, anomaly detection, and automated troubleshooting
- **Amazon SageMaker** for model training pipeline and continuous improvement
- **Amazon Timestream** for time-series air quality data storage
- **Amazon DynamoDB** for real-time heatmap data and user preferences
- **AWS Lambda** for serverless data processing and API endpoints

### Application Layer
- **Amazon Amplify** for mobile and web application hosting
- **Amazon Cognito** for user authentication and authorization
- **Amazon Location Service** for routing optimization based on air quality data
- **Amazon CloudFront** for global content delivery and caching

## Components and Interfaces

### Edge Processor Component

**Purpose**: Local processing of camera feeds to extract optical density measurements using AWS IoT Greengrass

**Key Classes**:
```python
class EdgeProcessor:
    def __init__(self, greengrass_config: GreengrassConfig, bedrock_client: BedrockClient)
    def process_frame(self, frame: VideoFrame) -> OpticalDensityMeasurement
    def get_model_version(self) -> str
    def update_model_from_bedrock(self, model_id: str) -> bool
    def sync_with_iot_core(self) -> bool

class BedrockVisionTransformer:
    def __init__(self, bedrock_client: BedrockClient, model_id: str)
    def invoke_model(self, frame: VideoFrame) -> FeatureVector
    def extract_features_with_bedrock(self, frame: VideoFrame) -> FeatureVector
    def calculate_optical_density(self, features: FeatureVector) -> float

class GreengrassManager:
    def deploy_model_update(self, model_artifact: str) -> bool
    def monitor_edge_health(self) -> EdgeHealthStatus
    def handle_offline_mode(self) -> None
```

**AWS Integration**:
- **AWS IoT Greengrass** for edge deployment and management
- **Amazon Bedrock** for Vision Transformer model inference
- **AWS IoT Core** for secure cloud communication
- **Amazon CloudWatch** for edge device monitoring

### Bedrock AI Service Component

**Purpose**: Leverage Amazon Bedrock for advanced AI model hosting and intelligent analysis

**Key Classes**:
```python
class BedrockModelManager:
    def __init__(self, bedrock_client: BedrockClient)
    def invoke_vision_model(self, image_data: bytes, model_id: str) -> ModelResponse
    def invoke_claude_for_analysis(self, air_quality_data: dict) -> AnalysisResult
    def invoke_titan_for_insights(self, historical_data: TimeSeriesData) -> InsightReport
    def get_model_performance_metrics(self, model_id: str) -> PerformanceMetrics

class BedrockGNNFusion:
    def __init__(self, bedrock_client: BedrockClient, model_id: str)
    def fuse_data_with_bedrock(self, camera_data: List[OpticalDensityMeasurement], 
                              satellite_data: AODData) -> AirQualityEstimate
    def optimize_fusion_weights(self, feedback_data: List[ValidationResult]) -> WeightUpdate
```

**AWS Integration**:
- **Amazon Bedrock Claude** for intelligent data interpretation and insights
- **Amazon Bedrock Titan** for multimodal analysis and pattern recognition
- **Custom Bedrock models** for specialized air quality estimation
- **Amazon SageMaker** integration for model training and deployment

### Amazon Q Intelligence Component

**Purpose**: Intelligent system monitoring, troubleshooting, and optimization using Amazon Q

**Key Classes**:
```python
class QIntelligenceManager:
    def __init__(self, q_client: QClient, cloudwatch_client: CloudWatchClient)
    def monitor_system_health(self) -> SystemHealthReport
    def detect_anomalies(self, metrics: List[Metric]) -> List[Anomaly]
    def generate_troubleshooting_recommendations(self, error_logs: List[LogEntry]) -> List[Recommendation]
    def optimize_resource_allocation(self, usage_patterns: UsageData) -> OptimizationPlan

class QChatInterface:
    def query_system_status(self, query: str) -> str
    def get_performance_insights(self, time_range: TimeRange) -> str
    def troubleshoot_issues(self, issue_description: str) -> TroubleshootingGuide
    def generate_operational_reports(self, report_type: str) -> Report
```

**AWS Integration**:
- **Amazon Q** for intelligent system monitoring and insights
- **Amazon CloudWatch** for metrics collection and alerting
- **AWS X-Ray** for distributed tracing and performance analysis
- **AWS Systems Manager** for automated remediation actions

### GNN Fusion Engine Component

**Purpose**: Combine camera optical density data with satellite AOD data using Amazon Bedrock-hosted Graph Neural Networks

**Key Classes**:
```python
class BedrockGNNFusionEngine:
    def __init__(self, bedrock_client: BedrockClient, model_id: str, sagemaker_client: SageMakerClient)
    def fuse_data_with_bedrock(self, camera_data: List[OpticalDensityMeasurement], 
                              satellite_data: AODData) -> AirQualityEstimate
    def update_graph_structure(self, camera_locations: List[Location]) -> None
    def retrain_model_with_sagemaker(self, training_data: TrainingDataset) -> str

class SatelliteDataIngester:
    def __init__(self, s3_client: S3Client, lambda_client: LambdaClient)
    def fetch_aod_data_from_s3(self, region: BoundingBox, timestamp: datetime) -> AODData
    def validate_data_quality(self, aod_data: AODData) -> bool
    def trigger_data_processing_lambda(self, data_location: str) -> str

class SpatialInterpolator:
    def __init__(self, bedrock_client: BedrockClient)
    def interpolate_with_bedrock(self, sparse_data: List[AirQualityEstimate], 
                                grid_resolution: float) -> GriddedData
    def optimize_interpolation_parameters(self) -> InterpolationConfig
```

**AWS Integration**:
- **Amazon Bedrock** for GNN model hosting and inference
- **Amazon SageMaker** for model training and retraining pipelines
- **Amazon S3** for satellite data storage and retrieval
- **AWS Lambda** for serverless data processing

### AQI Generator Component

**Purpose**: Convert air quality estimates to standardized AQI values and classifications

**Key Classes**:
```python
class AQIGenerator:
    def calculate_aqi(self, pm25_estimate: PM25Estimate) -> AQIValue
    def classify_safety(self, aqi_value: AQIValue) -> SafetyClassification
    def generate_health_advisory(self, aqi_value: AQIValue) -> HealthAdvisory

class AQIStandards:
    EPA_BREAKPOINTS = {...}  # EPA AQI breakpoint definitions
    def get_aqi_category(self, aqi_value: float) -> AQICategory
    def get_color_code(self, aqi_category: AQICategory) -> ColorCode
```

**Interfaces**:
- Input: PM2.5 estimates with uncertainty bounds
- Output: AQI values, safety classifications, color codes
- Configuration: AQI standard selection (EPA, WHO, local standards)

### Heatmap Service Component

**Purpose**: Generate real-time spatial visualizations of air quality data using AWS serverless architecture

**Key Classes**:
```python
class LambdaHeatmapService:
    def __init__(self, lambda_client: LambdaClient, dynamodb_client: DynamoDBClient)
    def generate_heatmap_lambda(self, air_quality_data: GriddedData) -> HeatmapTiles
    def update_real_time_dynamodb(self, new_data: List[AirQualityEstimate]) -> None
    def get_historical_heatmap_from_timestream(self, timestamp: datetime) -> HeatmapTiles
    def cache_tiles_in_s3(self, tiles: HeatmapTiles, cache_key: str) -> str

class CloudFrontTileDistribution:
    def __init__(self, cloudfront_client: CloudFrontClient)
    def distribute_map_tiles(self, tiles: MapTiles) -> CDNUrls
    def invalidate_cache(self, tile_keys: List[str]) -> None
    def optimize_cache_strategy(self, usage_patterns: UsageData) -> CacheConfig
```

**AWS Integration**:
- **AWS Lambda** for serverless heatmap generation
- **Amazon DynamoDB** for real-time tile storage
- **Amazon Timestream** for historical data queries
- **Amazon S3** for tile caching and storage
- **Amazon CloudFront** for global tile distribution

## Data Models

### Core Data Structures

```python
@dataclass
class VideoFrame:
    timestamp: datetime
    camera_id: str
    location: Location
    frame_data: np.ndarray
    metadata: FrameMetadata

@dataclass
class OpticalDensityMeasurement:
    timestamp: datetime
    camera_id: str
    location: Location
    optical_density: float
    confidence: float
    atmospheric_conditions: AtmosphericConditions

@dataclass
class PM25Estimate:
    timestamp: datetime
    location: Location
    pm25_value: float
    uncertainty: float
    data_sources: List[str]
    quality_flags: List[str]

@dataclass
class AirQualityEstimate:
    timestamp: datetime
    location: Location
    pm25_estimate: PM25Estimate
    aqi_value: float
    safety_classification: SafetyClassification
    confidence_interval: Tuple[float, float]

@dataclass
class Location:
    latitude: float
    longitude: float
    altitude: Optional[float] = None
    accuracy: Optional[float] = None

@dataclass
class SafetyClassification:
    category: str  # "Safe", "Unsafe"
    aqi_category: str  # "Good", "Moderate", "Unhealthy", etc.
    color_code: str
    health_advisory: str
```

### Database Schema

**Time-series Data (Amazon Timestream)**:
```sql
-- Air quality measurements
database: matis_vayu
table: air_quality_measurements
dimensions: camera_id, location_hash, safety_category
measures: pm25_value, aqi_value, optical_density, confidence
time: timestamp

-- System performance metrics
table: system_metrics
dimensions: component_name, instance_id, aws_service
measures: processing_latency, accuracy_score, uptime_percentage, bedrock_invocations
time: timestamp
```

**NoSQL Data (Amazon DynamoDB)**:
```json
// Real-time heatmap tiles
{
  "TableName": "HeatmapTiles",
  "PartitionKey": "tile_id",
  "SortKey": "timestamp",
  "Attributes": {
    "tile_data": "Binary",
    "zoom_level": "Number",
    "bounding_box": "Map",
    "ttl": "Number"
  }
}

// User preferences and settings
{
  "TableName": "UserPreferences",
  "PartitionKey": "user_id",
  "Attributes": {
    "location_preferences": "Map",
    "notification_settings": "Map",
    "api_key_hash": "String",
    "cognito_sub": "String"
  }
}
```

**Relational Data (Amazon RDS PostgreSQL)**:
```sql
-- Camera registry with geospatial support
CREATE TABLE cameras (
    camera_id VARCHAR(50) PRIMARY KEY,
    location GEOGRAPHY(POINT, 4326) NOT NULL,
    camera_type VARCHAR(20),
    installation_date TIMESTAMP,
    status VARCHAR(20),
    greengrass_core_id VARCHAR(100),
    bedrock_model_version VARCHAR(50)
);

-- API keys and rate limiting (integrated with Cognito)
CREATE TABLE api_keys (
    key_id UUID PRIMARY KEY,
    cognito_user_id VARCHAR(255),
    key_hash VARCHAR(255),
    rate_limit INTEGER,
    created_at TIMESTAMP,
    expires_at TIMESTAMP
);
```

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

Before defining the correctness properties, let me analyze the acceptance criteria from the requirements to determine which are testable as properties.

### Property Reflection

After analyzing the acceptance criteria, I identified several areas where properties can be consolidated to eliminate redundancy:

- **Timing properties**: Multiple timing requirements can be grouped by response type (processing, API, synchronization)
- **Data format properties**: Format support requirements can be combined into comprehensive format handling
- **Privacy properties**: Multiple privacy requirements can be consolidated into privacy preservation
- **Offline operation properties**: Offline capabilities can be combined into comprehensive offline functionality
- **Data lifecycle properties**: Retention and deletion requirements can be unified

### Correctness Properties

Property 1: **System Response Time Bounds**
*For any* system operation (camera connection, frame processing, API request, heatmap generation), the response time should not exceed the specified maximum for that operation type (5s for camera connection, 2s for frame processing, 500ms for API requests, 5min for heatmaps)
**Validates: Requirements 1.1, 1.3, 4.1, 5.1, 10.2**

Property 2: **Optical Density Calculation Correctness**
*For any* video frame with known atmospheric conditions, the calculated optical density should follow Beer-Lambert law principles and produce physically plausible values
**Validates: Requirements 1.2**

Property 3: **Format Compatibility**
*For any* supported video format (CCTV, traffic camera, dashcam) or data export format (CSV, JSON), the system should successfully process or generate valid output
**Validates: Requirements 1.4, 6.4, 10.1**

Property 4: **Privacy Preservation**
*For any* video frame processed or user data stored, no raw video data should be transmitted over the network, and all personally identifiable information should be encrypted using HTTPS/TLS
**Validates: Requirements 1.5, 8.1, 8.2, 8.3**

Property 5: **Classification Completeness**
*For any* optical density measurement, the AQI generator should always produce a valid Safe/Unsafe classification with proper color coding
**Validates: Requirements 2.1, 4.2**

Property 6: **Update Frequency Compliance**
*For any* air quality monitoring session, the time between consecutive updates should never exceed 60 seconds
**Validates: Requirements 2.4**

Property 7: **Data Fusion Consistency**
*For any* combination of camera optical density data and satellite AOD data, the GNN fusion engine should always combine them with camera data weighted higher than satellite data
**Validates: Requirements 3.1, 3.3**

Property 8: **Spatial Resolution Guarantee**
*For any* generated air quality estimate, the spatial resolution should be sub-100 meters and satellite data should be retrieved within 30 minutes
**Validates: Requirements 3.2, 3.4**

Property 9: **Data Freshness and Availability**
*For any* heatmap request or dashboard access, the response should include valid timestamps and historical data should be available for the past 24 hours minimum
**Validates: Requirements 4.3, 4.4, 6.1, 6.2**

Property 10: **Location-Based Functionality**
*For any* user location search or map area selection, the system should return appropriate air quality data and detailed metrics for that location
**Validates: Requirements 5.2, 6.3**

Property 11: **Route Optimization Correctness**
*For any* route request, the mobile app should provide optimized paths that consider air quality data in the routing algorithm
**Validates: Requirements 5.3**

Property 12: **Notification Triggering**
*For any* significant air quality change, push notifications should be sent to all subscribed users in the affected area
**Validates: Requirements 5.4**

Property 13: **Offline Operation Capability**
*For any* offline period up to 2-4 hours, the system should continue functioning using cached data and models, then synchronize when connectivity is restored
**Validates: Requirements 5.5, 9.2, 9.3**

Property 14: **System Resilience**
*For any* camera feed failure or increased system load, the system should continue operating with remaining resources and automatically scale when needed
**Validates: Requirements 7.3, 7.5**

Property 15: **Data Lifecycle Management**
*For any* processed air quality data, it should be stored for minimum 30 days, and user data deletion requests should complete within 24 hours
**Validates: Requirements 7.4, 8.4**

Property 16: **Edge Processing Independence**
*For any* edge processor deployment, it should run TensorFlow Lite models locally, auto-configure within 10 minutes, and consume less than 50W power
**Validates: Requirements 9.1, 9.4, 9.5**

Property 17: **API Rate Limiting and Error Handling**
*For any* API key, rate limiting should be enforced at 1000 requests per hour, and authentication failures should return appropriate HTTP error codes
**Validates: Requirements 10.3, 10.5**

Property 18: **Real-time Data Streaming**
*For any* WebSocket connection request, the system should provide real-time air quality data streaming with proper connection management
**Validates: Requirements 10.4**

## Error Handling

The system implements comprehensive error handling across all layers:

### Edge Processing Errors
- **Camera Connection Failures**: AWS IoT Greengrass automatic retry with exponential backoff, fallback to cached Bedrock models
- **Bedrock Model Inference Errors**: Graceful degradation to local TensorFlow Lite models, Amazon Q automated troubleshooting
- **Hardware Resource Constraints**: Dynamic quality adjustment, AWS IoT Device Management for resource monitoring

### Data Processing Errors
- **Satellite Data Unavailability**: Fallback to camera-only estimates with Amazon Bedrock confidence scoring
- **Bedrock GNN Fusion Failures**: Revert to individual sensor estimates, Amazon Q root cause analysis
- **Invalid Optical Density Values**: AWS Lambda data validation, Amazon CloudWatch anomaly detection

### AWS Service Integration Errors
- **Bedrock Service Limits**: Automatic request throttling, Amazon Q optimization recommendations
- **DynamoDB Throttling**: Exponential backoff with jitter, auto-scaling configuration
- **Lambda Cold Starts**: Provisioned concurrency for critical functions, performance monitoring
- **API Gateway Rate Limiting**: Proper HTTP status codes, Amazon CloudWatch metrics and alarms

### Network and Communication Errors
- **IoT Core Connectivity Loss**: Local data buffering in Greengrass, automatic synchronization on reconnection
- **API Rate Limiting**: Proper HTTP status codes via API Gateway, retry-after headers, client-side backoff
- **Authentication Failures**: Amazon Cognito secure error messages, audit logging, account lockout protection

### User Interface Errors
- **Location Services Unavailable**: Manual location entry, Amazon Location Service fallback
- **CloudFront CDN Failures**: Alternative tile sources, error state displays via Amplify
- **Offline Data Staleness**: Clear timestamp indicators, Amazon Q data freshness analysis

## Testing Strategy

The testing approach combines unit testing for specific scenarios with property-based testing for comprehensive coverage:

### Unit Testing Focus
- **Integration points** between edge processors and cloud services
- **Specific edge cases** like extreme weather conditions or camera malfunctions
- **Error conditions** such as network failures or invalid data formats
- **User interface interactions** and state management
- **Security features** including encryption and authentication

### Property-Based Testing Configuration
- **Minimum 100 iterations** per property test to ensure statistical confidence
- **AWS-native testing tools**: Amazon Bedrock model evaluation, SageMaker model validation
- **Hypothesis (Python)** or **fast-check (TypeScript)** for property test implementation
- **AWS X-Ray** for distributed tracing during testing
- **Amazon Q** for intelligent test result analysis and optimization recommendations

### Property Test Implementation
Each correctness property will be implemented as a property-based test with AWS service integration:
**Feature: matis-vayu, Property {number}: {property_text}**

Example test structure:
```python
@given(camera_feeds=camera_feed_generator(), 
       weather_conditions=weather_generator())
def test_bedrock_optical_density_calculation(camera_feeds, weather_conditions):
    """Feature: matis-vayu, Property 2: Optical density calculation correctness"""
    bedrock_client = boto3.client('bedrock-runtime')
    
    for feed in camera_feeds:
        result = invoke_bedrock_vision_model(bedrock_client, feed, weather_conditions)
        assert result.follows_beer_lambert_law()
        assert result.is_physically_plausible()
        
        # Log metrics to CloudWatch for Amazon Q analysis
        cloudwatch.put_metric_data(
            Namespace='MatisVayu/Testing',
            MetricData=[{
                'MetricName': 'OpticalDensityAccuracy',
                'Value': result.accuracy_score
            }]
        )
```

### AWS-Integrated Performance Testing
- **Amazon Bedrock model performance** under various inference loads
- **API Gateway response times** with different throttling configurations
- **Lambda cold start optimization** for heatmap generation functions
- **DynamoDB read/write capacity** scaling under load
- **IoT Greengrass edge performance** across different hardware configurations

### Security and Compliance Testing
- **Amazon Cognito authentication** flow validation
- **AWS IAM permission** boundary testing
- **Data encryption in transit and at rest** verification using AWS KMS
- **GDPR compliance** with automated data deletion via Amazon Q recommendations
- **Amazon GuardDuty** integration for threat detection testing