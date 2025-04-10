# Introduction:

Computer vision is changing the way we interact with the world. But beyond the buzzwords, what does it actually take to bring a vision-based system to life? And how can developers start building real-world applications without reinventing the wheel?

In this article, we’ll walk you through a practical use case in retail: loss prevention at self-checkout using computer vision and deep learning. This tutorial is beginner friendly and built around an open-source project and [Intel® Distribution of OpenVINO™ toolkit](https://github.com/openvinotoolkit/openvino). This solution also leverages Intel [DLStreamer](https://github.com/dlstreamer/dlstreamer/) which is a powerful tool designed to make AI inference at the edge fast and scalable.

We’ll break down the key components you need to know:

* What is Computer Vision?
We’ll explain how machines "see" using deep learning models like YOLO for object detection and EfficientNet for image classification.

* Using DLStreamer for Real-Time Inference
Learn how to deploy these models efficiently using DLStreamer, a streaming pipeline toolkit optimized for edge devices.

* Extracting Inference Metadata
Discover how to pull out actionable insights like tracking objects inside a region of interest (ROI) to build smart business logic such as detecting theft or item misplacement.

Whether you’re just starting out in AI or looking for a real-world computer vision project to dig into, this article will give you a solid foundation and hands-on tools to start building.