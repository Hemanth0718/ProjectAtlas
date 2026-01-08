import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time

# Import your existing prediction code
from finalCollector4 import predict_repo_health

# Page configuration
st.set_page_config(
    page_title="GitHub Repo Health Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .health-score {
        font-size: 4rem;
        font-weight: bold;
        text-align: center;
        padding: 1rem;
        border-radius: 15px;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .explanation-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .very-healthy { background-color: #d4edda; color: #155724; border-color: #28a745; }
    .healthy { background-color: #d1ecf1; color: #0c5460; border-color: #17a2b8; }
    .moderate { background-color: #fff3cd; color: #856404; border-color: #ffc107; }
    .concerning { background-color: #f8d7da; color: #721c24; border-color: #dc3545; }
    .unhealthy { background-color: #f5c6cb; color: #721c24; border-color: #c82333; }
    .strength-item { color: #28a745; font-weight: bold; }
    .weakness-item { color: #dc3545; font-weight: bold; }
    .metric-value { font-size: 1.2rem; font-weight: bold; color: #1f77b4; }
    .metric-label { font-size: 0.9rem; color: #666; }
</style>
""", unsafe_allow_html=True)


def create_gauge_chart(score):
    """Create an eye-catching gauge chart for the health score"""
    # Convert anomaly score to health score (0-100 scale)
    health_score = (1 - score) * 100

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=health_score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Health Score", 'font': {'size': 24}},
        delta={'reference': 50, 'increasing': {'color': "green"}},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 40], 'color': '#ff6b6b'},
                {'range': [40, 70], 'color': '#ffd93d'},
                {'range': [70, 85], 'color': '#6bcf7f'},
                {'range': [85, 100], 'color': '#4ecdc4'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 70
            }
        }
    ))

    fig.update_layout(
        height=300,
        margin=dict(l=50, r=50, t=50, b=50)
    )
    return fig


def create_radar_chart(metrics):
    """Create a radar chart for key metrics"""
    categories = ['Commit Activity', 'Contributor Health', 'Issue Management', 'Code Stability', 'Community Health']

    # Normalize metrics for radar chart (0-1 scale)
    commit_health = min(metrics['commit_velocity_avg'] / 50, 1.0)  # Cap at 50 commits/week
    contributor_health = min(metrics['contributor_velocity_avg'] / 20, 1.0)  # Cap at 20 contributors/week
    issue_health = 1 - min(metrics['issue_backlog_rate_6mo'], 1.0)
    stability_health = 1 - min(metrics['days_since_last_push'] / 365, 1.0)
    community_health = min(metrics['stargazers_count'] / 10000, 1.0)  # Cap at 10k stars

    values = [commit_health, contributor_health, issue_health, stability_health, community_health]

    fig = go.Figure(data=go.Scatterpolar(
        r=values + [values[0]],  # Close the radar
        theta=categories + [categories[0]],
        fill='toself',
        fillcolor='rgba(31, 119, 180, 0.3)',
        line=dict(color='rgb(31, 119, 180)', width=2),
        name="Repository Health"
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )),
        showlegend=False,
        height=400,
        margin=dict(l=50, r=50, t=50, b=50)
    )

    return fig


def create_timeseries_chart(commit_ts, contrib_ts):
    """Create timeseries charts for commit and contributor activity"""
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Commit Activity Over Time', 'Contributor Activity Over Time'),
        vertical_spacing=0.1
    )

    if not commit_ts.empty:
        fig.add_trace(
            go.Scatter(x=commit_ts.index, y=commit_ts.values,
                       name='Commits', line=dict(color='#1f77b4')),
            row=1, col=1
        )

    if not contrib_ts.empty:
        fig.add_trace(
            go.Scatter(x=contrib_ts.index, y=contrib_ts.values,
                       name='Contributors', line=dict(color='#ff7f0e')),
            row=2, col=1
        )

    fig.update_layout(height=500, showlegend=True)
    fig.update_xaxes(title_text="Date", row=2, col=1)
    fig.update_yaxes(title_text="Commits per Week", row=1, col=1)
    fig.update_yaxes(title_text="Contributors per Week", row=2, col=1)

    return fig


def create_detailed_metrics_tables(metrics):
    """Create three focused tables for specific metrics"""

    # Table 1: Commit Metrics
    commit_metrics = [
        {'Metric': 'Average Velocity', 'Value': f"{metrics['commit_velocity_avg']:.2f}", 'Unit': 'commits/week',
         'Description': 'Average weekly commits'},
        {'Metric': 'Standard Deviation', 'Value': f"{metrics['commit_velocity_std']:.2f}", 'Unit': '',
         'Description': 'Commit activity consistency'},
        {'Metric': 'Median Velocity', 'Value': f"{metrics['commit_velocity_median']:.2f}", 'Unit': 'commits/week',
         'Description': 'Median weekly commits'},
        {'Metric': 'Trend', 'Value': f"{metrics['commit_velocity_trend']:+.2f}", 'Unit': '/week',
         'Description': 'Weekly commit trend'},
    ]

    # Table 2: Contributor Metrics
    contributor_metrics = [
        {'Metric': 'Average Contributors', 'Value': f"{metrics['contributor_velocity_avg']:.2f}",
         'Unit': 'contributors/week', 'Description': 'Average weekly contributors'},
        {'Metric': 'Standard Deviation', 'Value': f"{metrics['contributor_velocity_std']:.2f}", 'Unit': '',
         'Description': 'Contributor consistency'},
        {'Metric': 'Median Contributors', 'Value': f"{metrics['contributor_velocity_median']:.2f}",
         'Unit': 'contributors/week', 'Description': 'Median weekly contributors'},
        {'Metric': 'Trend', 'Value': f"{metrics['contributor_velocity_trend']:+.2f}", 'Unit': '/week',
         'Description': 'Weekly contributor trend'},
        {'Metric': 'Bus Factor', 'Value': f"{metrics['bus_factor']}", 'Unit': '',
         'Description': 'Number of key contributors'},
        {'Metric': 'Atypical Lines', 'Value': f"{metrics['atypical_contributor_lines_added']:,}", 'Unit': 'lines',
         'Description': 'Lines by top contributors'},
    ]

    # Table 3: Project Status Metrics
    project_metrics = [
        {'Metric': 'Issue Backlog Rate', 'Value': f"{metrics['issue_backlog_rate_6mo']:.1%}", 'Unit': '',
         'Description': 'Open vs created issues'},
        {'Metric': 'PR Backlog Rate', 'Value': f"{metrics['pr_backlog_rate_6mo']:.1%}", 'Unit': '',
         'Description': 'Open vs created PRs'},
        {'Metric': 'Days Since Last Push', 'Value': f"{metrics['days_since_last_push']}", 'Unit': 'days',
         'Description': 'Recent activity'},
        {'Metric': 'Stargazers Count', 'Value': f"{metrics['stargazers_count']:,}", 'Unit': 'stars',
         'Description': 'Repository popularity'},
        {'Metric': 'Vulnerabilities', 'Value': f"{metrics['vuln_count']}", 'Unit': '',
         'Description': 'Known security issues'},
        {'Metric': 'Avg CVSS Score', 'Value': f"{metrics['avg_cvss_score']:.1f}", 'Unit': '',
         'Description': 'Security severity'},
    ]

    return {
        'commit': pd.DataFrame(commit_metrics),
        'contributor': pd.DataFrame(contributor_metrics),
        'project': pd.DataFrame(project_metrics)
    }


def generate_score_explanation(metrics, score):
    """Generate dynamic explanation for the health score based on key metrics"""

    strengths = []
    weaknesses = []

    # Analyze commit activity
    commit_avg = metrics['commit_velocity_avg']
    if commit_avg > 20:
        strengths.append("Excellent commit velocity")
    elif commit_avg > 10:
        strengths.append("Good commit activity")
    elif commit_avg > 5:
        pass  # Neutral
    else:
        weaknesses.append("Low commit frequency")

    # Analyze commit stability (standard deviation)
    commit_std = metrics['commit_velocity_std']
    if commit_std < commit_avg * 0.3 and commit_avg > 0:
        strengths.append("Highly consistent commit patterns")
    elif commit_std > commit_avg * 1.5 and commit_avg > 0:
        weaknesses.append("Inconsistent commit patterns")

    # Analyze contributor health
    contributor_avg = metrics['contributor_velocity_avg']
    if contributor_avg > 10:
        strengths.append("Strong contributor base")
    elif contributor_avg > 5:
        strengths.append("Good contributor engagement")
    elif contributor_avg > 2:
        pass  # Neutral
    else:
        weaknesses.append("Limited contributor engagement")

    # Analyze bus factor
    bus_factor = metrics['bus_factor']
    if bus_factor >= 5:
        strengths.append("Excellent bus factor")
    elif bus_factor >= 3:
        pass  # Neutral
    else:
        weaknesses.append("Low bus factor")

    # Analyze issue management
    backlog_rate = metrics['issue_backlog_rate_6mo']
    if backlog_rate < 0.1:
        strengths.append("Outstanding issue management")
    elif backlog_rate < 0.2:
        strengths.append("Effective issue management")
    elif backlog_rate < 0.3:
        pass  # Neutral
    elif backlog_rate < 0.5:
        weaknesses.append("Moderate issue backlog")
    else:
        weaknesses.append("High issue backlog")

    # Analyze recent activity
    days_since_push = metrics['days_since_last_push']
    if days_since_push < 7:
        strengths.append("Very recent activity")
    elif days_since_push < 30:
        strengths.append("Recent activity")
    elif days_since_push < 90:
        pass  # Neutral
    elif days_since_push < 180:
        weaknesses.append("Limited recent activity")
    else:
        weaknesses.append("Stale repository")

    # Analyze community health
    stars = metrics['stargazers_count']
    if stars > 5000:
        strengths.append("Strong community adoption")
    elif stars > 1000:
        strengths.append("Good community interest")
    elif stars > 100:
        pass  # Neutral
    else:
        weaknesses.append("Limited community adoption")

    # Analyze security
    vuln_count = metrics['vuln_count']
    if vuln_count == 0:
        strengths.append("No known vulnerabilities")
    elif vuln_count > 5:
        weaknesses.append("Multiple security vulnerabilities")

    # Generate explanation text
    explanation_parts = []

    # Add overall assessment
    health_score = (1 - score) * 100
    if health_score >= 85:
        overall = "This repository demonstrates **excellent health** with strong development activity, stable contributor engagement, and effective maintenance practices."
    elif health_score >= 70:
        overall = "This repository shows **good health** with solid development activity and contributor engagement, though some areas could be improved."
    elif health_score >= 50:
        overall = "This repository has **moderate health** with a mix of strengths and weaknesses. Focus on consistency and maintenance could boost the score."
    elif health_score >= 30:
        overall = "This repository shows **concerning health** with several areas needing attention in development activity and maintenance."
    else:
        overall = "This repository has **critical health issues** requiring immediate attention to development activity and maintenance practices."

    explanation_parts.append(f"### 📋 **Overall Assessment:**\n{overall}")

    if strengths:
        explanation_parts.append("### 🎯 **Key Strengths:**")
        for strength in strengths:
            explanation_parts.append(f"<span class='strength-item'>✓ {strength}</span>")

    if weaknesses:
        explanation_parts.append("### ⚠️ **Areas for Improvement:**")
        for weakness in weaknesses:
            explanation_parts.append(f"<span class='weakness-item'>● {weakness}</span>")

    return "\n\n".join(explanation_parts), strengths, weaknesses


def create_strength_weakness_chart(strengths, weaknesses):
    """Create a bar chart showing strengths vs weaknesses count"""
    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=['Strengths', 'Weaknesses'],
        y=[len(strengths), len(weaknesses)],
        marker_color=['#28a745', '#dc3545'],
        text=[len(strengths), len(weaknesses)],
        textposition='auto',
    ))

    fig.update_layout(
        title="Balance of Strengths vs Weaknesses",
        xaxis_title="Category",
        yaxis_title="Count",
        height=300,
        showlegend=False
    )

    return fig


def get_health_class(score):
    """Determine health classification based on score"""
    health_score = (1 - score) * 100
    if health_score >= 85:
        return "very-healthy", "⭐ VERY HEALTHY", "#28a745"
    elif health_score >= 70:
        return "healthy", "✅ HEALTHY", "#17a2b8"
    elif health_score >= 50:
        return "moderate", "🟡 MODERATE", "#ffc107"
    elif health_score >= 30:
        return "concerning", "🟠 CONCERNING", "#fd7e14"
    else:
        return "unhealthy", "🔴 UNHEALTHY", "#dc3545"


def create_metric_card(label, value, delta=None, delta_type="normal"):
    """Create a styled metric card"""
    col1, col2, col3 = st.columns([2, 1, 1])

    with col1:
        st.markdown(f'<div class="metric-label">{label}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="metric-value">{value}</div>', unsafe_allow_html=True)

    if delta:
        with col3:
            if delta_type == "positive":
                st.metric("", "", delta=delta, delta_color="normal")
            elif delta_type == "negative":
                st.metric("", "", delta=delta, delta_color="inverse")
            else:
                st.metric("", "", delta=delta)


def main():
    # Header
    st.markdown(
        '<h1 class="main-header">🚀 Project Atlas: Quantifying the Human and Geopolitical Risks in Open-Source Dependencies</h1>',
        unsafe_allow_html=True)

    # Sidebar for input
    with st.sidebar:
        st.header("🔍 Analyze Repository")
        repo_input = st.text_input("Enter GitHub repository:", placeholder="owner/repo")
        analyze_btn = st.button("Analyze Health", type="primary", use_container_width=True)

        st.markdown("---")
        st.markdown("### 📊 About")
        st.markdown("""
        This tool analyzes GitHub repositories using machine learning to assess their health based on:
        - **Commit Activity** 📈
        - **Contributor Engagement** 👥
        - **Issue Management** 🎯
        - **Code Stability** 🔧
        - **Security** 🔒
        - **Community** 🌟
        """)

    # Main content area
    if analyze_btn and repo_input:
        if '/' not in repo_input:
            st.error("❌ Please use format: owner/repo")
            return

        with st.spinner(f"🔍 Analyzing {repo_input}... This may take a minute."):
            try:
                result = predict_repo_health(repo_input)
                metrics = result['metrics']
                score = result['anomaly_score']
                commit_ts = result['commit_timeseries']
                contrib_ts = result['contributor_timeseries']

                # Get health classification
                health_class, health_text, health_color = get_health_class(score)
                health_score = (1 - score) * 100

                # Generate dynamic explanation
                explanation, strengths, weaknesses = generate_score_explanation(metrics, score)

                # Create layout with columns
                col1, col2, col3 = st.columns([1, 2, 1])

                with col2:
                    # Health score display
                    st.markdown(f"""
                    <div class="health-score {health_class}" style="border-color: {health_color}">
                        {health_text}<br>
                        <span style="font-size: 2rem;">Score: {health_score:.1f}/100</span>
                    </div>
                    """, unsafe_allow_html=True)

                # Top metrics row
                st.subheader("📈 Key Metrics Overview")
                col1, col2, col3, col4, col5 = st.columns(5)

                with col1:
                    st.metric(
                        label="Commit Velocity",
                        value=f"{metrics['commit_velocity_avg']:.1f}/week",
                        delta=f"{metrics['commit_velocity_trend']:+.1f}/week"
                    )

                with col2:
                    st.metric(
                        label="Bus Factor",
                        value=metrics['bus_factor'],
                        delta=None
                    )

                with col3:
                    days_color = "normal" if metrics['days_since_last_push'] < 30 else "inverse"
                    st.metric(
                        label="Days Since Push",
                        value=metrics['days_since_last_push'],
                        delta="Recent" if metrics['days_since_last_push'] < 30 else "Stale",
                        delta_color=days_color
                    )

                with col4:
                    backlog_color = "normal" if metrics['issue_backlog_rate_6mo'] < 0.3 else "inverse"
                    st.metric(
                        label="Issue Backlog",
                        value=f"{metrics['issue_backlog_rate_6mo']:.1%}",
                        delta="Low" if metrics['issue_backlog_rate_6mo'] < 0.3 else "High",
                        delta_color=backlog_color
                    )

                with col5:
                    st.metric(
                        label="Stars",
                        value=f"{metrics['stargazers_count']:,}",
                        delta=None
                    )

                # Score Explanation
                st.markdown("---")
                st.markdown("## 📝 Health Analysis")
                st.markdown('<div class="explanation-box">', unsafe_allow_html=True)
                st.markdown(explanation, unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

                # Strengths vs Weaknesses Chart
                if strengths or weaknesses:
                    col1, col2 = st.columns([2, 1])
                    with col1:
                        strength_weakness_chart = create_strength_weakness_chart(strengths, weaknesses)
                        st.plotly_chart(strength_weakness_chart, use_container_width=True)
                    with col2:
                        st.metric("Strengths Identified", len(strengths))
                        st.metric("Areas for Improvement", len(weaknesses))

                # Charts row
                st.markdown("---")
                st.subheader("📊 Health Visualization")
                chart_col1, chart_col2 = st.columns(2)

                with chart_col1:
                    gauge_fig = create_gauge_chart(score)
                    st.plotly_chart(gauge_fig, use_container_width=True)

                with chart_col2:
                    radar_fig = create_radar_chart(metrics)
                    st.plotly_chart(radar_fig, use_container_width=True)

                # Timeseries charts
                if not commit_ts.empty or not contrib_ts.empty:
                    st.markdown("---")
                    st.subheader("📈 Activity Over Time")
                    timeseries_fig = create_timeseries_chart(commit_ts, contrib_ts)
                    st.plotly_chart(timeseries_fig, use_container_width=True)

                # Detailed metrics analysis
                st.markdown("---")
                st.subheader("🔍 Detailed Metrics Analysis")
                st.info("📊 Below are the exact numbers used to calculate the health score:")

                # Create multiple tables
                tables = create_detailed_metrics_tables(metrics)

                # Display tables in tabs
                tab1, tab2, tab3 = st.tabs(["📈 Commit Metrics", "👥 Contributor Metrics", "📊 Project Status"])

                with tab1:
                    st.dataframe(tables['commit'], use_container_width=True, hide_index=True)

                with tab2:
                    st.dataframe(tables['contributor'], use_container_width=True, hide_index=True)

                with tab3:
                    st.dataframe(tables['project'], use_container_width=True, hide_index=True)

                # Raw metrics (expandable)
                with st.expander("📋 View All Raw Metrics"):
                    st.json(metrics)

                # Recommendations based on score
                st.markdown("---")
                st.subheader("💡 Actionable Recommendations")

                if health_class == "very-healthy":
                    st.success("""
                    **Excellent!** This repository is in great health. Consider:
                    - Maintaining current development practices
                    - Documenting processes for sustainability
                    - Mentoring new contributors to maintain bus factor
                    - Continuing security monitoring
                    """)
                elif health_class == "healthy":
                    st.info("""
                    **Good health!** Some areas for improvement:
                    - Monitor issue backlog regularly
                    - Encourage more contributor engagement
                    - Maintain consistent commit activity
                    - Review security vulnerabilities
                    """)
                elif health_class == "moderate":
                    st.warning("""
                    **Moderate health.** Focus on:
                    - Reducing issue backlog by dedicating time for triage
                    - Increasing regular contributions
                    - Engaging with community through discussions
                    - Ensuring recent activity with regular updates
                    - Addressing security concerns
                    """)
                elif health_class == "concerning":
                    st.error("""
                    **Health concerns detected.** Priority actions:
                    - Address open issues promptly
                    - Increase development activity
                    - Recruit more maintainers
                    - Review bus factor risks
                    - Prioritize security fixes
                    """)
                else:  # unhealthy
                    st.error("""
                    **Critical health issues.** Immediate actions needed:
                    - Urgent attention to development activity
                    - Major issue backlog cleanup
                    - Assess project viability and maintenance
                    - Seek additional maintainers
                    - Address critical security vulnerabilities
                    """)

            except Exception as e:
                st.error(f"❌ Error analyzing repository: {str(e)}")
                st.info("💡 Make sure the repository exists and is accessible with your GitHub token.")

    else:
        # Welcome screen when no analysis is running
        st.markdown("""
        <div style='text-align: center; padding: 4rem 2rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 15px; color: white;'>
            <h2 style='color: white; margin-bottom: 2rem;'>Welcome to Project Atlas! 🚀</h2>
            <p style='font-size: 1.2rem; margin-bottom: 2rem;'>
                Quantifying the Human and Geopolitical Risks in Open-Source Dependencies
            </p>
        </div>
        """, unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("### 📈 Commit Analysis")
            st.markdown("""
            - Commit frequency trends
            - Development velocity
            - Code change patterns
            - Activity consistency
            """)

        with col2:
            st.markdown("### 👥 Contributor Health")
            st.markdown("""
            - Contributor engagement
            - Bus factor calculation
            - Team stability
            - Knowledge distribution
            """)

        with col3:
            st.markdown("### 🎯 Maintenance")
            st.markdown("""
            - Issue backlog management
            - Recent activity
            - Response times
            - Project upkeep
            """)

        st.markdown("---")
        st.info(
            "💡 **How to use:** Enter a GitHub repository in the format `owner/repo` in the sidebar and click 'Analyze Health'.")


if __name__ == "__main__":
    main()