WhatsApp Challenge Analysis Tool
This tool is designed to measure and analyze WhatsApp group conversations from various challenges/programs. It provides comprehensive analytics to help track, analyze, and improve challenge management in an efficient and accurate way.
Key Features:

Message Analytics: Counts total messages and breaks them down by participant roles (managers, instructors, participants)
Participation Tracking: Monitors individual contribution levels across different user categories
Group Dynamics: Tracks members who leave the group with timestamps
Activity Patterns: Analyzes group activity by days and hours to identify peak engagement times
Response Time Monitoring: Measures how quickly management responds to participant questions
Advanced Analytics: Enables cross-referencing different metrics for deeper insights

Use Cases:
The tool helps organizations running WhatsApp-based challenges (such as dietary programs, fitness challenges, etc.) to:

Maintain balanced workload distribution among staff
Identify highly engaged vs. inactive participants
Understand optimal timing for activities
Monitor service quality through response times
Generate comprehensive reports comparing different challenges
Make data-driven improvements to program delivery

The system appears to be specifically designed for Hebrew-speaking organizations running structured group programs through WhatsApp.

Here's a short explanation of each code file's responsibility:

## **app.py** - Main Application Interface
- **Main Streamlit app** that provides the web UI
- Handles file uploads (WhatsApp chat exports)
- Manages user interface elements (sidebar filters, tabs, role editing)
- Orchestrates all other modules to display analytics and visualizations
- Creates 4 main tabs: Overview, Single Challenge, Compare Challenges, and Average metrics

## **parser.py** - Data Processing Engine  
- **Parses WhatsApp chat export files** (.txt format)
- Extracts timestamps, messages, senders, and system events from raw text
- Handles Hebrew text normalization and date/time parsing
- Detects system events (people joining/leaving, admin actions, etc.)
- Converts raw chat data into structured DataFrames for analysis

## **roles.py** - User Role Classification
- **Automatically categorizes participants** into roles (manager, guide, participant)
- Uses name patterns and system event analysis to infer roles
- Identifies managers by looking at who performs admin actions
- Provides role mapping functionality with Hebrew keyword detection

## **analysis.py** - Data Analytics Functions
- **Performs all statistical calculations** on the chat data
- Counts messages by role, challenge, time periods
- Tracks people who left groups and participation metrics
- Calculates daily/hourly activity patterns
- Generates aggregated statistics across multiple challenges

## **visualization.py** - Chart Generation
- **Creates all matplotlib charts and graphs**
- Generates daily activity plots, hourly patterns, and comparison charts
- Handles visualization formatting (grids, labels, legends)
- Provides consistent chart styling across the application

Each file has a clear separation of concerns: parsing → role assignment → analysis → visualization → UI presentation.