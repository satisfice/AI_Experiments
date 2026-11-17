#!/usr/bin/env python3

import html as html_mod
import json
import statistics
import sys
import textwrap
import click
from pathlib import Path
from typing import NamedTuple
from collections import Counter, defaultdict
import plotly.graph_objects as go
from config import (abbreviate_model_name, get_model_color, model_supports_temperature, get_format_instruction,
                    summary_model_keys)
from data_models import TrialKey, DEFAULT_TARGET_DIR
from file_io import RESULTS_FILENAME, QUALITY_FILENAME, companion_path, find_results_file
from utils import format_error, print_error, detect_preamble_leak
# Format colours, extensions and display labels come from formats.json (format_registry).
from format_registry import format_color, format_named
from issue_registry import current_issue_key, issue_label, issue_level, normalize_issue_keys
from cleanup_labels import cleanup_label


_REPORT_HEAD_AND_CSS = """<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8" />
    <title>Item Frequency Distribution Report</title>
    <script src="https://cdn.plot.ly/plotly-3.3.1.min.js" integrity="sha256-4rD3fugVb/nVJYUv5Ky3v+fYXoouHaBSP20WIJuEiWg=" crossorigin="anonymous"></script>
    <style>
        :root {
            --plot-min-width: 600px;
        }
        body {
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }
        .header {
            background-color: #fff;
            padding: 20px;
            border-radius: 5px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        .header-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        h1 {
            margin: 0;
            color: #333;
        }
        .filter-section {
            margin-bottom: 15px;
            display: flex;
            align-items: center;
            gap: 15px;
            flex-wrap: wrap;
        }
        .filter-section h3 {
            margin: 0;
            color: #555;
            font-size: 14px;
            font-weight: 600;
            text-transform: uppercase;
            white-space: nowrap;
        }
        .filter-row {
            display: flex;
            gap: 15px;
            flex-wrap: wrap;
            align-items: center;
        }
        .filter-item {
            display: flex;
            align-items: center;
            gap: 5px;
        }
        .filter-item input {
            cursor: pointer;
        }
        .filter-item label {
            cursor: pointer;
            font-size: 14px;
            color: #333;
        }
        /* Format and model filter checkboxes with color coding */
        .format-filter,
        .model-filter,
        .hardness-filter {
            appearance: none;
            -webkit-appearance: none;
            width: 18px;
            height: 18px;
            border: 2px solid;
            border-radius: 3px;
            cursor: pointer;
            background-color: white;
            transition: all 0.2s ease;
            position: relative;
        }
        .format-filter:checked,
        .model-filter:checked,
        .hardness-filter:checked {
            background-color: currentColor;
        }
        #plots-container {
            margin-top: 20px;
            display: flex;
            flex-direction: column;
            gap: 30px;
            padding-left: 5px;
            padding-right: 30px;
            min-width: 0;
            box-sizing: border-box;
        }
        .prompt-column {
            display: contents;
        }
        .prompt-column-header {
            display: none;
        }
        .column-toggle-btn {
            padding: 8px 16px;
            font-size: 14px;
            color: #fff;
            background-color: #007bff;
            border: none;
            border-radius: 4px;
            cursor: pointer;
            transition: background-color 0.2s ease;
            font-weight: 600;
            white-space: nowrap;
        }
        .column-toggle-btn:hover {
            background-color: #0056b3;
        }
        .column-toggle-btn:active {
            background-color: #004085;
        }
        .column-btn-group {
            display: flex;
            flex-direction: column;
            align-items: stretch;
        }
        .clear-all-btn {
            padding: 3px 8px;
            font-size: 12px;
            cursor: pointer;
            background-color: #f0f0f0;
            border: 1px solid #ccc;
            border-radius: 3px;
            white-space: nowrap;
            flex-shrink: 0;
        }
        .clear-all-btn:hover {
            background-color: #ddd;
        }
        .progress-section {
            display: none;
            margin-top: 4px;
        }
        .progress-section.visible {
            display: block;
        }
        .progress-bar-container {
            width: 100%;
            height: 4px;
            background-color: #e0e0e0;
            border-radius: 2px;
            overflow: hidden;
        }
        .progress-bar-fill {
            height: 100%;
            background: linear-gradient(90deg, #4CAF50, #45a049);
            width: 0%;
            transition: width 0.1s ease;
        }
        /* Hide button in header when in dual-column mode */
        body.columns-2 #column-toggle-btn {
            display: none;
        }
        /* Right column title: white text so it doesn't compete with the left column */
        body.columns-2 .column:not(.column-left) h1 {
            color: #fff;
        }
        /* Button in right column header (dual-column mode only) */
        .right-column-toggle-btn {
            padding: 8px 16px;
            font-size: 14px;
            color: #fff;
            background-color: #007bff;
            border: none;
            border-radius: 4px;
            cursor: pointer;
            font-weight: 600;
            white-space: nowrap;
        }
        .right-column-toggle-btn:hover {
            background-color: #0056b3;
        }
        .right-column-toggle-btn:active {
            background-color: #004085;
        }
        .plot-title {
            font-weight: 600;
            font-size: 14px;
            color: #333;
            margin-bottom: 10px;
        }
        .plot-section {
            display: flex;
            flex-direction: column;
        }
        .plot-section.hidden {
            display: none;
        }
        .plot-wrapper {
            background-color: #fff;
            border-radius: 5px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            border: 4px solid #ddd;
            padding: 10px;
            display: block;
            flex: 1;
            width: 100%;
            overflow: hidden;
        }
        .plot-wrapper > div {
            width: 100% !important;
            height: 100% !important;
        }
        .plot-wrapper .plotly-graphdiv {
            width: 100% !important;
            height: 100% !important;
        }
        .plot-wrapper.hidden {
            display: none;
        }
        .plot-section.plot-loading .plot-wrapper {
            background-color: #e0e0e0;
            min-height: 400px;
        }
        /* Cleanup tooltip */
        #cleanup-tooltip {
            display: none;
            position: fixed;
            background: #fff;
            border: 1px solid #bbb;
            border-radius: 4px;
            padding: 8px 12px;
            max-width: 640px;
            z-index: 9999;
            font-size: 13px;
            line-height: 1.6;
            box-shadow: 2px 4px 10px rgba(0,0,0,0.18);
            pointer-events: none;
            white-space: normal;
        }
        /* Item counts popup */
        #item-counts-overlay {
            display: none;
            position: fixed;
            top: 0; left: 0; right: 0; bottom: 0;
            background: rgba(0,0,0,0.4);
            z-index: 10000;
        }
        #item-counts-popup {
            display: none;
            position: fixed;
            top: 50%; left: 50%;
            transform: translate(-50%, -50%);
            background: #fff;
            border-radius: 6px;
            border: 4px solid transparent;
            padding: 16px;
            box-shadow: 0 4px 24px rgba(0,0,0,0.3);
            width: 620px;
            max-width: 90vw;
            z-index: 10001;
        }
        #item-counts-popup-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            margin-bottom: 8px;
        }
        #item-counts-subtitle {
            font-size: 11px;
            color: #666;
            margin-bottom: 3px;
        }
        #item-counts-close {
            width: 28px;
            height: 28px;
            font-size: 14px;
            font-weight: bold;
            cursor: pointer;
            border: 1px solid #ccc;
            border-radius: 4px;
            background: #f0f0f0;
            line-height: 1;
        }
        #item-counts-close:hover {
            background: #ddd;
        }
        /* Dual-column layout */
        .column {
            display: none;  /* Hidden by default, shown only in dual-column mode */
        }
        body.columns-2 {
            margin: 0;
            display: flex;
            height: 100vh;
            overflow: hidden;
        }
        body.columns-2 .column {
            flex: 1;
            min-width: 0;
            display: flex;
            flex-direction: column;
            overflow-y: scroll;
            overflow-x: hidden;
            scrollbar-gutter: stable;
            padding: 0 10px;
            box-sizing: border-box;
        }
        body.columns-2 .column > * {
            flex-shrink: 0;
            width: 100%;
            min-width: 0;
            box-sizing: border-box;
        }
    </style>
</head>
<body>
    <div id="main-content">
    <div class="header">
        <div class="header-top">
            <h1>Item Frequency Distribution Report</h1>
            <div class="column-btn-group">
                <button id="column-toggle-btn" class="column-toggle-btn">Two Columns</button>
                <div class="progress-section" id="progress-section">
                    <div class="progress-bar-container">
                        <div class="progress-bar-fill" id="progress-bar-fill"></div>
                    </div>
                </div>
            </div>
        </div>

        <div class="filter-section">
            <h3>Experiment</h3>
            <div class="filter-row" id="experiment-filters">
"""


def _build_report_footer(x_items_display, trial_key_y_values, max_y, plot_configs, trial_key_hardness=None):
    """Build the closing HTML/JS block (aggregation data + script), with the
    dynamic plot data embedded as JSON."""
    if trial_key_hardness is None:
        trial_key_hardness = {}
    return """    </div>
    </div>

    <div id="cleanup-tooltip"></div>

    <div id="item-counts-overlay"></div>

    <div id="item-counts-popup"
         onmouseover="if(_icHideTimer){clearTimeout(_icHideTimer);_icHideTimer=null;}"
         onmouseleave="_icScheduleHide();">
        <div id="item-counts-popup-header">
            <div>
                <div id="item-counts-subtitle"></div>
                <span id="item-counts-title" style="font-weight:600; font-size:14px;">Item Counts per Trial</span>
            </div>
            <button id="item-counts-close" onclick="closeItemCountsPopup();">X</button>
        </div>
        <div id="item-counts-chart" style="width:100%; height:350px;"></div>
    </div>

    <script>
        var _icPinned = false;
        var _icHideTimer = null;
        var _icCurrentBtn = null;

        function _icRender(btn) {
            var raw = btn.getAttribute('data-trial-counts');
            var data = JSON.parse(raw);
            var popup = document.getElementById('item-counts-popup');
            popup.style.borderColor = data.borderColor || '#ddd';
            document.getElementById('item-counts-subtitle').textContent = data.subtitle || '';
            popup.style.display = 'block';
            if (_icCurrentBtn !== btn) {
                _icCurrentBtn = btn;
                Plotly.newPlot('item-counts-chart', [{
                    type: 'bar',
                    x: data.trials,
                    y: data.counts,
                    marker: { color: data.barColor || '#636363' },
                    hovertemplate: 'Trial %{x}<br>Items: %{y}<extra></extra>'
                }], {
                    height: 350,
                    margin: { l: 50, r: 20, t: 20, b: 50 },
                    xaxis: { title: 'Trial', dtick: 1 },
                    yaxis: { title: 'Item Count' },
                    bargap: 0.1,
                    autosize: true
                });
            }
        }

        function showItemCountsPopup(btn) {
            if (_icHideTimer) { clearTimeout(_icHideTimer); _icHideTimer = null; }
            if (!_icPinned) _icRender(btn);
        }

        function pinItemCountsPopup(btn) {
            if (_icHideTimer) { clearTimeout(_icHideTimer); _icHideTimer = null; }
            _icRender(btn);
            _icPinned = true;
            document.getElementById('item-counts-overlay').style.display = 'block';
        }

        function closeItemCountsPopup() {
            _icPinned = false;
            _icCurrentBtn = null;
            document.getElementById('item-counts-popup').style.display = 'none';
            document.getElementById('item-counts-overlay').style.display = 'none';
        }

        function _icScheduleHide() {
            if (_icPinned) return;
            if (_icHideTimer) clearTimeout(_icHideTimer);
            _icHideTimer = setTimeout(function() {
                _icHideTimer = null;
                if (!_icPinned) {
                    document.getElementById('item-counts-popup').style.display = 'none';
                    _icCurrentBtn = null;
                }
            }, 150);
        }

        document.getElementById('item-counts-overlay').addEventListener('click', function(e) {
            if (e.target === this) closeItemCountsPopup();
        });

        // Shared tooltip for .cleanup-indicator, .prompt-indicator, and .hardness-indicator
        (function() {
            var tooltip = document.getElementById('cleanup-tooltip');
            var SELECTOR = '.cleanup-indicator, .prompt-indicator, .hardness-indicator';
            document.addEventListener('mouseover', function(e) {
                var el = e.target.closest(SELECTOR);
                if (!el) return;
                var raw = el.getAttribute('data-tooltip-html') || '';
                tooltip.innerHTML = raw;
                tooltip.style.display = 'block';
            });
            document.addEventListener('mousemove', function(e) {
                if (tooltip.style.display === 'none') return;
                var x = e.clientX + 14;
                var y = e.clientY + 14;
                // Keep tooltip within viewport
                var tw = tooltip.offsetWidth, th = tooltip.offsetHeight;
                if (x + tw > window.innerWidth)  x = e.clientX - tw - 6;
                if (y + th > window.innerHeight) y = e.clientY - th - 6;
                tooltip.style.left = x + 'px';
                tooltip.style.top  = y + 'px';
            });
            document.addEventListener('mouseout', function(e) {
                var el = e.target.closest(SELECTOR);
                if (!el) return;
                tooltip.style.display = 'none';
            });
        })();

        // Store data for dynamic aggregation
        const aggregationData = {
            items: """ + json.dumps(x_items_display) + """,
            trialKeyData: """ + json.dumps(trial_key_y_values) + """,
            trialKeyHardness: """ + json.dumps(trial_key_hardness) + """,
            globalMaxY: """ + str(int(max_y)) + """
        };
        const plotConfigs = """ + json.dumps(plot_configs) + """;

        // Snapshot of main-content HTML before any Plotly rendering — only bare <div>
        // placeholders, no SVG. Used by initializeDualColumns instead of cloneNode(true).
        const mainContentTemplate = document.getElementById('main-content').innerHTML;

        // Build lookup map for O(1) access by divId, pre-compute per-plot max Y
        const plotConfigMap = {};
        plotConfigs.forEach(function(cfg) {
            plotConfigMap[cfg.divId] = cfg;
            cfg.maxY = Math.max.apply(null, cfg.data[0].y);
        });

        // Dynamic Y-axis max for individual plots (updated as filters change)
        var currentMaxY = aggregationData.globalMaxY;

        // Return full yaxis config: range rounded up to next tick boundary, ticks excluding 0
        function yAxisConfig(maxY) {
            if (maxY <= 0) return {range: [0, 1]};
            var rough = maxY / 5;
            var mag = Math.pow(10, Math.floor(Math.log10(rough || 1)));
            var step = mag;
            var nice = [1, 2, 5, 10];
            for (var i = 0; i < nice.length; i++) {
                if (nice[i] * mag >= rough) { step = nice[i] * mag; break; }
            }
            var ceilMax = Math.ceil(maxY / step) * step;
            var vals = [];
            for (var v = step; v <= ceilMax * 1.001; v += step) {
                vals.push(Math.round(v * 1e9) / 1e9);
            }
            return {range: [0, ceilMax], tickmode: 'array', tickvals: vals};
        }

        // Build a relayout update object for yaxis from yAxisConfig
        function yAxisRelayout(maxY) {
            var update = {};
            var cfg = yAxisConfig(maxY);
            for (var k in cfg) { update['yaxis.' + k] = cfg[k]; }
            return update;
        }

        // Lazy rendering: IntersectionObserver renders plots as they scroll into view
        var activeObservers = [];

        function observePlots(container) {
            // In two-column mode, columns are the scroll containers; otherwise use viewport
            var scrollRoot = (container.classList && container.classList.contains('column')) ? container : null;

            var observer = new IntersectionObserver(function(entries) {
                entries.forEach(function(entry) {
                    if (entry.isIntersecting) {
                        var div = entry.target;
                        var cfg = plotConfigMap[div.id];
                        if (cfg) {
                            var layout = Object.assign({}, cfg.layout);
                            layout.yaxis = Object.assign({}, cfg.layout.yaxis, yAxisConfig(currentMaxY));
                            Plotly.newPlot(div, cfg.data, layout);
                            var section = div.closest('.plot-section');
                            if (section) section.classList.remove('plot-loading');
                        }
                        observer.unobserve(div);
                    }
                });
            }, { root: scrollRoot, rootMargin: '500px' });

            container.querySelectorAll('.plotly-graph-div').forEach(function(div) {
                if (!div.classList.contains('js-plotly-plot')) {
                    var section = div.closest('.plot-section');
                    if (section) section.classList.add('plot-loading');
                    observer.observe(div);
                }
            });

            activeObservers.push(observer);
            return observer;
        }

        function cleanupObservers() {
            activeObservers.forEach(function(obs) { obs.disconnect(); });
            activeObservers = [];
        }

        // Update Y-axis scale for all individual plots based on visible plot maximums
        var yAxisScaleTimeout;
        function updatePlotYAxisScale() {
            // Find all active containers
            var containers = [];
            if (isInTwoColumnMode && savedColumns) {
                containers = [savedColumns.column1, savedColumns.column2];
            } else {
                var mc = document.getElementById('main-content');
                if (mc) containers = [mc];
            }

            // Find max Y across all visible plots in all containers
            var maxY = 0;
            containers.forEach(function(container) {
                container.querySelectorAll('.plot-section:not(.hidden):not(.aggregated-plot-section)').forEach(function(section) {
                    var plotDiv = section.querySelector('.plotly-graph-div');
                    if (plotDiv) {
                        var cfg = plotConfigMap[plotDiv.id];
                        if (cfg && cfg.maxY > maxY) maxY = cfg.maxY;
                    }
                });
            });

            if (maxY === 0) maxY = 1;
            if (maxY === currentMaxY) return;  // Skip relayout if scale unchanged
            currentMaxY = maxY;

            // Update only visible rendered individual plots' Y-axis ranges
            containers.forEach(function(container) {
                container.querySelectorAll('.plot-section:not(.hidden) .js-plotly-plot').forEach(function(plotDiv) {
                    if (plotDiv.id === 'graph-aggregated') return;
                    Plotly.relayout(plotDiv, yAxisRelayout(maxY));
                });
            });
        }

        // Recalculate aggregated plot based on visible plots, scoped to one container
        function updateAggregatedPlot(primaryContainer) {
            const selectedExps = new Set(Array.from(primaryContainer.querySelectorAll('.exp-filter'))
                .filter(function(cb) { return cb.checked; }).map(function(cb) { return cb.value; }));
            const selectedPrompts = new Set(Array.from(primaryContainer.querySelectorAll('.prompt-filter'))
                .filter(function(cb) { return cb.checked; }).map(function(cb) { return cb.value; }));
            const selectedFormats = new Set(Array.from(primaryContainer.querySelectorAll('.format-filter'))
                .filter(function(cb) { return cb.checked && !cb.classList.contains('agg-toggle'); }).map(function(cb) { return cb.value; }));
            const selectedModels = new Set(Array.from(primaryContainer.querySelectorAll('.model-filter'))
                .filter(function(cb) { return cb.checked; }).map(function(cb) { return cb.value; }));
            const selectedTemps = new Set(Array.from(primaryContainer.querySelectorAll('.temp-filter'))
                .filter(function(cb) { return cb.checked; }).map(function(cb) { return cb.value; }));
            const selectedHardness = new Set(Array.from(primaryContainer.querySelectorAll('.hardness-filter'))
                .filter(function(cb) { return cb.checked; }).map(function(cb) { return cb.value; }));

            // Sum y_values from all matching trial keys
            const aggregatedY = new Array(aggregationData.items.length).fill(0);
            const itemLen = aggregationData.items.length;

            // Pre-build filter check for efficiency
            const hasFilters = selectedExps.size > 0 && selectedPrompts.size > 0 &&
                               selectedFormats.size > 0 && selectedModels.size > 0 && selectedTemps.size > 0;

            if (hasFilters) {
                const trialKeys = Object.keys(aggregationData.trialKeyData);
                for (let i = 0; i < trialKeys.length; i++) {
                    const trialKeyStr = trialKeys[i];
                    const parts = trialKeyStr.split('|');
                    const fmt = parts[0];
                    const model = parts[1];
                    const temp = parts[2];
                    const exp = parts[3];
                    const prompt = parts[4];
                    const hardness = aggregationData.trialKeyHardness[trialKeyStr] || 'soft';

                    // Check if this trial key matches all selected filters
                    if (selectedExps.has(exp) && selectedPrompts.has(prompt) &&
                        selectedFormats.has(fmt) && selectedModels.has(model) && selectedTemps.has(temp) &&
                        selectedHardness.has(hardness)) {
                        // Sum y values across all matching trial keys
                        const yValues = aggregationData.trialKeyData[trialKeyStr];
                        for (let j = 0; j < itemLen; j++) {
                            aggregatedY[j] += yValues[j];
                        }
                    }
                }
            }

            // Render aggregated plot scoped to this container (full item set on X-axis)
            // Y-axis max is the sum of the most frequently appearing item in selected filters
            var aggMaxY = Math.max.apply(null, aggregatedY) || 1;
            var aggPlot = primaryContainer.querySelector('[id="graph-aggregated"]');
            if (aggPlot) {
                Plotly.react(aggPlot, [{
                    type: 'bar',
                    x: aggregationData.items,
                    y: aggregatedY,
                    marker: {color: '#636363'},
                    hovertemplate: '<b>%{x}</b><br>Count: %{y}<extra></extra>'
                }], {
                    height: 600,
                    showlegend: false,
                    hovermode: 'x unified',
                    margin: {l: 50, r: 10, t: 40, b: 200},
                    xaxis: {tickangle: 90},
                    yaxis: yAxisConfig(aggMaxY),
                    autosize: true,
                    bargap: 0.02,
                    hoverlabel: {font: {size: 16}}
                });
                requestAnimationFrame(function() { Plotly.Plots.resize(aggPlot); });
            }

            // Calculate and update aggregated plot header with statistics
            const totalItems = aggregatedY.reduce(function(sum, val) { return sum + val; }, 0);
            const uniqueItems = aggregatedY.filter(function(val) { return val > 0; }).length;
            const newTitle = 'Aggregated Results (' + totalItems + ' items; ' + uniqueItems + ' unique)';

            var titleDiv = primaryContainer.querySelector('[id="aggregated-title"]');
            if (titleDiv) {
                titleDiv.textContent = newTitle;
            }
        }

        // Handle dual-column layout if requested
        function initializeDualColumns() {
            const mainContent = document.getElementById('main-content');

            // Build columns from the pre-render template (bare <div> placeholders, no SVG).
            // This is nearly instant compared to cloneNode(true) on a rendered Plotly document.
            const clone1 = document.createElement('div');
            clone1.innerHTML = mainContentTemplate;
            const clone2 = document.createElement('div');
            clone2.innerHTML = mainContentTemplate;

            const column1 = document.createElement('div');
            column1.className = 'column column-left';
            column1.appendChild(clone1);

            const column2 = document.createElement('div');
            column2.className = 'column';
            column2.appendChild(clone2);

            mainContent.style.display = 'none';
            document.body.classList.add('columns-2');
            document.body.appendChild(column1);
            document.body.appendChild(column2);

            savedColumns = { column1: column1, column2: column2, mainContent: mainContent };

            // Add toggle button to right column header
            const rightHeader = column2.querySelector('.header');
            if (rightHeader) {
                const rightHeaderTop = rightHeader.querySelector('.header-top');
                if (rightHeaderTop) {
                    const rightToggleBtn = document.createElement('button');
                    rightToggleBtn.id = 'right-column-toggle-btn';
                    rightToggleBtn.className = 'right-column-toggle-btn';
                    rightToggleBtn.textContent = 'Single Column';
                    rightToggleBtn.addEventListener('click', function() {
                        document.getElementById('column-toggle-btn').click();
                    });
                    rightHeaderTop.appendChild(rightToggleBtn);
                }
            }

            column1.addEventListener('scroll', function() { column2.scrollTop = column1.scrollTop; });
            column2.addEventListener('scroll', function() { column1.scrollTop = column2.scrollTop; });

            // Set up event listeners and lazy-render plots via IntersectionObserver
            cleanupObservers();
            setupColumnEventListeners(column1);
            setupColumnEventListeners(column2);
            observePlots(column1);
            observePlots(column2);
            updatePlotYAxisScale();
        }

        // Don't initialize dual columns on page load - start in single column mode
        // User can toggle to dual columns with the button

        // Column-scoped visibility: each column's checkboxes control only
        // that column's plots. In single-column mode, scope is the document.
        var columnContainers = document.querySelectorAll('.column');
        var primaryContainer;  // The container used for aggregated plot calculation
        if (columnContainers.length === 0) {
            columnContainers = [document];
            primaryContainer = document;
        } else {
            primaryContainer = columnContainers[0];  // Left column in dual-column mode
        }

        var aggregatedPlotTimeouts = new WeakMap();  // Per-container debounce timers

        function updateColumnVisibility(container) {
            var selectedExps = new Set(Array.from(container.querySelectorAll('.exp-filter'))
                .filter(function(cb) { return cb.checked; }).map(function(cb) { return cb.value; }));
            var selectedPrompts = new Set(Array.from(container.querySelectorAll('.prompt-filter'))
                .filter(function(cb) { return cb.checked; }).map(function(cb) { return cb.value; }));
            var selectedFormats = new Set(Array.from(container.querySelectorAll('.format-filter'))
                .filter(function(cb) { return cb.checked; }).map(function(cb) { return cb.value; }));
            var selectedModels = new Set(Array.from(container.querySelectorAll('.model-filter'))
                .filter(function(cb) { return cb.checked; }).map(function(cb) { return cb.value; }));
            var selectedTemps = new Set(Array.from(container.querySelectorAll('.temp-filter'))
                .filter(function(cb) { return cb.checked; }).map(function(cb) { return cb.value; }));

            const selectedHardness = new Set(Array.from(container.querySelectorAll('.hardness-filter'))
                .filter(function(cb) { return cb.checked; }).map(function(cb) { return cb.value; }));

            container.querySelectorAll('.plot-section:not(.aggregated-plot-section)').forEach(function(section) {
                var shouldShow = selectedExps.has(section.getAttribute('data-experiment')) &&
                                 selectedPrompts.has(section.getAttribute('data-prompt')) &&
                                 selectedFormats.has(section.getAttribute('data-format')) &&
                                 selectedModels.has(section.getAttribute('data-model')) &&
                                 selectedTemps.has(section.getAttribute('data-temperature')) &&
                                 selectedHardness.has(section.getAttribute('data-hardness'));
                section.classList.toggle('hidden', !shouldShow);
            });

            // Debounce aggregated plot update per container
            var existingTimeout = aggregatedPlotTimeouts.get(container);
            if (existingTimeout) clearTimeout(existingTimeout);
            aggregatedPlotTimeouts.set(container, setTimeout(function() {
                updateAggregatedPlot(container);
            }, 100));

            // Debounce global Y-axis scale update (cross-column)
            clearTimeout(yAxisScaleTimeout);
            yAxisScaleTimeout = setTimeout(updatePlotYAxisScale, 100);
        }

        function resizeColumnPlots(container) {
            container.querySelectorAll('.js-plotly-plot').forEach(function(plotDiv) {
                var plotSection = plotDiv.closest('.plot-section');
                if (!plotSection || !plotSection.classList.contains('hidden')) {
                    Plotly.Plots.resize(plotDiv);
                }
            });
        }

        function setupColumnEventListeners(container) {
            // This function sets up all event listeners for a column
            // It needs to be called both on page load and after creating dual columns

            // Style format checkboxes: outline with format color, fill on check
            container.querySelectorAll('.format-filter').forEach(function(checkbox) {
                var color = checkbox.getAttribute('data-color');
                if (color) {
                    checkbox.style.borderColor = color;
                    checkbox.style.color = color;
                    checkbox.addEventListener('change', function() {
                        this.style.backgroundColor = this.checked ? color : 'white';
                    });
                    if (checkbox.checked) {
                        checkbox.style.backgroundColor = color;
                    }
                }
            });

            // Style model checkboxes: outline with model color, fill on check
            container.querySelectorAll('.model-filter').forEach(function(checkbox) {
                var color = checkbox.getAttribute('data-color');
                if (color) {
                    checkbox.style.borderColor = color;
                    checkbox.style.color = color;
                    checkbox.addEventListener('change', function() {
                        this.style.backgroundColor = this.checked ? color : 'white';
                    });
                    if (checkbox.checked) {
                        checkbox.style.backgroundColor = color;
                    }
                }
            });

            // Style hardness checkboxes: outline with hardness color (red=hard, green=soft), fill on check
            container.querySelectorAll('.hardness-filter').forEach(function(checkbox) {
                var color = checkbox.getAttribute('data-color');
                if (color) {
                    checkbox.style.borderColor = color;
                    checkbox.style.color = color;
                    checkbox.addEventListener('change', function() {
                        this.style.backgroundColor = this.checked ? color : 'white';
                    });
                    if (checkbox.checked) {
                        checkbox.style.backgroundColor = color;
                    }
                }
            });

            // Handle aggregated plot toggle
            container.querySelectorAll('.agg-toggle').forEach(function(aggToggle) {
                var aggSection = container.querySelector('.aggregated-plot-section');
                if (aggSection) {
                    aggToggle.addEventListener('change', function() {
                        aggSection.classList.toggle('hidden', !this.checked);
                        resizeColumnPlots(container);
                    });
                }
            });

            // Handle Clear All / Select All button for format checkboxes
            // Guard against duplicate listeners when this function is called more than once
            // on the same container (e.g. initial document scope + mainContent on column revert)
            container.querySelectorAll('.clear-all-btn').forEach(function(btn) {
                if (btn._clearAllBound) return;
                btn._clearAllBound = true;
                btn.addEventListener('click', function() {
                    var filterClass = btn.getAttribute('data-filter-class');
                    var checkboxes = container.querySelectorAll('.' + filterClass);
                    var isClearAll = btn.textContent.trim() === 'Clear All';
                    checkboxes.forEach(function(cb) {
                        if (cb.checked !== !isClearAll) {
                            cb.checked = !isClearAll;
                            cb.dispatchEvent(new Event('change'));
                        }
                    });
                    btn.textContent = isClearAll ? 'Select All' : 'Clear All';
                });
            });

            // Attach change listeners to all filter checkboxes in this column
            container.querySelectorAll('.exp-filter, .prompt-filter, .format-filter, .model-filter, .temp-filter, .hardness-filter')
                .forEach(function(checkbox) {
                    checkbox.addEventListener('change', function() {
                        updateColumnVisibility(container);
                    });
                });

            // Initialize visibility for this column
            updateColumnVisibility(container);
        }

        // Set up event listeners for initial column containers
        columnContainers.forEach(function(container) {
            setupColumnEventListeners(container);
        });

        // Lazy-render individual plots via IntersectionObserver
        if (columnContainers[0] === document) {
            observePlots(document.getElementById('main-content') || document.body);
        } else {
            columnContainers.forEach(function(container) {
                observePlots(container);
            });
        }

        // Update aggregated plot immediately (always visible at the top)
        columnContainers.forEach(function(container) {
            updateAggregatedPlot(container);
        });

        // Initialize Y-axis scale for individual plots
        updatePlotYAxisScale();

        // Column mode toggle
        var isInTwoColumnMode = false;
        var columnToggleBtn = document.getElementById('column-toggle-btn');
        var savedColumns = null;  // Store column references for cleanup

        function updateColumnModeButton() {
            if (isInTwoColumnMode) {
                columnToggleBtn.textContent = 'Single Column';
            } else {
                columnToggleBtn.textContent = 'Two Columns';
            }
        }

        columnToggleBtn.addEventListener('click', function() {
            if (isInTwoColumnMode) {
                // Switch to single column mode
                isInTwoColumnMode = false;
                document.body.classList.remove('columns-2');

                // Remove columns from DOM and show main content
                cleanupObservers();
                if (savedColumns) {
                    savedColumns.column1.remove();
                    savedColumns.column2.remove();
                    savedColumns.mainContent.style.display = 'block';
                    savedColumns = null;
                }

                // Re-setup listeners and re-observe any unrendered plots
                var mainContent = document.getElementById('main-content');
                if (mainContent) {
                    setupColumnEventListeners(mainContent);
                    observePlots(mainContent);
                    updatePlotYAxisScale();
                    // Resize already-rendered plots after layout reflow
                    setTimeout(function() {
                        mainContent.querySelectorAll('.js-plotly-plot').forEach(function(plotDiv) {
                            Plotly.Plots.resize(plotDiv);
                        });
                    }, 50);
                }
            } else {
                // Switch to two column mode
                isInTwoColumnMode = true;
                initializeDualColumns();
            }
            updateColumnModeButton();
        });

        updateColumnModeButton();

        // Resize all visible Plotly plots when window is resized (includes browser zoom)
        var windowResizeTimeout;
        window.addEventListener('resize', function() {
            clearTimeout(windowResizeTimeout);
            windowResizeTimeout = setTimeout(function() {
                var containers = [];
                if (isInTwoColumnMode && savedColumns) {
                    containers = [savedColumns.column1, savedColumns.column2];
                } else {
                    var mc = document.getElementById('main-content');
                    if (mc) containers = [mc];
                }
                containers.forEach(function(container) {
                    resizeColumnPlots(container);
                });
            }, 150);
        });
    </script>

</body>
</html>"""


def get_file_extension(format_name):
    """Convert data format name (any case) to filename extension; an unknown name is
    returned lowercased."""
    fmt = format_named(format_name)
    return fmt.extension if fmt else format_name.lower()


def hsl_to_rgb(h, s, l):
    """
    Convert HSL (hue [0-360], saturation [0-100], lightness [0-100]) to RGB hex color.
    """
    s = s / 100.0
    l = l / 100.0

    c = (1 - abs(2 * l - 1)) * s
    h_prime = h / 60.0
    x = c * (1 - abs(h_prime % 2 - 1))

    if h_prime < 1:
        r, g, b = c, x, 0
    elif h_prime < 2:
        r, g, b = x, c, 0
    elif h_prime < 3:
        r, g, b = 0, c, x
    elif h_prime < 4:
        r, g, b = 0, x, c
    elif h_prime < 5:
        r, g, b = x, 0, c
    else:
        r, g, b = c, 0, x

    m = l - c / 2
    r = int((r + m) * 255)
    g = int((g + m) * 255)
    b = int((b + m) * 255)

    return f'#{r:02x}{g:02x}{b:02x}'


def _model_supports_temperature_safe(model_name):
    """Check whether a model supports temperature, defaulting to True
    (adjust the color) if that can't be determined."""
    if not model_name:
        return True
    try:
        return model_supports_temperature(model_name)
    except Exception:
        return True


def _parse_temperature(temperature_str, default=1.0):
    """Parse a temperature string into a float. Handles the "None" string
    JSON serialization produces for a None temperature, and falls back to
    `default` for anything else invalid."""
    if temperature_str == "None" or temperature_str is None:
        return default
    try:
        return float(temperature_str)
    except (ValueError, TypeError):
        return default


def _hex_to_rgb(hex_color):
    """Parse a '#rrggbb' (or 'rrggbb') string into (r, g, b) 0-255 ints."""
    hex_color = hex_color.lstrip('#')
    return int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)


def _rgb_to_hsl(r, g, b):
    """Convert 0-255 RGB values to (hue 0-360, saturation 0-1, lightness 0-1)."""
    r_norm, g_norm, b_norm = r / 255.0, g / 255.0, b / 255.0
    max_c, min_c = max(r_norm, g_norm, b_norm), min(r_norm, g_norm, b_norm)
    l = (max_c + min_c) / 2

    if max_c == min_c:
        return 0, 0, l

    d = max_c - min_c
    s = d / (2 - max_c - min_c) if l > 0.5 else d / (max_c + min_c)
    if max_c == r_norm:
        h = (60 * ((g_norm - b_norm) / d) + 360) % 360
    elif max_c == g_norm:
        h = (60 * ((b_norm - r_norm) / d) + 120) % 360
    else:
        h = (60 * ((r_norm - g_norm) / d) + 240) % 360
    return h, s, l


def adjust_color_by_temperature(base_color_hex, temperature_str, model_name=None, max_temperature=2.0):
    """
    Adjust color based on temperature if model supports it.
    For models that support temperature: adjust from soft to vivid based on temperature
    For models that don't support temperature: return base color (more saturated)

    Args:
        base_color_hex: color in #rrggbb format
        temperature_str: temperature as string (e.g., "0.0", "1.0", "2.0")
        model_name: name of the model (for checking temperature support)
        max_temperature: temperature value that gives maximum vividness
    """
    if not _model_supports_temperature_safe(model_name):
        # Model doesn't support temperature: increase saturation of the base color instead.
        from color_picker import increase_saturation
        return increase_saturation(base_color_hex, factor=1.4)

    temp_value = _parse_temperature(temperature_str)
    # Normalize temperature (0.0 to 1.0 scale)
    temp_factor = min(temp_value / max_temperature, 1.0)

    r, g, b = _hex_to_rgb(base_color_hex)
    h, _saturation, _lightness = _rgb_to_hsl(r, g, b)

    # Adjust saturation and lightness based on temperature
    # Low temp: soft (low saturation, higher lightness)
    # High temp: vivid (high saturation, medium lightness)
    new_saturation = 30 + (temp_factor * 70)   # 30-100% (soft to vivid)
    new_lightness = 70 - (temp_factor * 25)    # 70-45% (soft to darker)

    return hsl_to_rgb(h, new_saturation, new_lightness)


def load_results_json(json_path):
    """Load and parse results.json with UTF-8 encoding and error handling"""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except UnicodeDecodeError as e:
        # Find line number by counting newlines up to error position
        with open(json_path, 'rb') as f:
            content_before = f.read(e.start)
            line_num = content_before.count(b'\n') + 1
        raise ValueError(
            f"Character encoding error in {json_path} at line {line_num}: {e.reason}"
        )
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Invalid JSON in {json_path} at line {e.lineno}, column {e.colno}: {e.msg}"
        )


def _accumulate_entry_counts(result, entry):
    """Update `result` (a TrialKey -> stats dict, from aggregate_items_by_format_and_model)
    with the item counts from one results.json entry."""
    metadata = entry['metadata']
    model = metadata['model']
    format_type = metadata['format']
    experiment = metadata.get('experiment', 'unknown')
    prompt = metadata.get('prompt', 'unknown')
    temperature = str(metadata.get('temperature', 'default'))
    format_hardness = metadata.get('formatHardness', 'unknown')
    items = entry.get('items', [])

    # Filter out preamble text
    filtered_items = [item for item in items if not detect_preamble_leak(item)]

    key = TrialKey(model, temperature, format_type, format_hardness, experiment, prompt)
    result[key]["counter"].update(filtered_items)
    result[key]["per_trial_counts"].append(len(filtered_items))
    result[key]["trial_count"] += 1
    if "filename" in entry:
        result[key]["filenames"].append(entry["filename"])


def aggregate_items_by_format_and_model(data):
    """
    For each unique TrialKey (model, temperature, format, format_hardness,
    experiment, prompt), count items (filtered) and track number of trials (files).
    Returns: dict[TrialKey] -> dict with Counter, trial_count, per_trial_counts, filenames
    """
    result = defaultdict(lambda: {"counter": Counter(), "trial_count": 0, "per_trial_counts": [], "filenames": []})

    for ext, entries in data.items():
        # Skip non-file-type entries (like malformedOutput metadata)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            _accumulate_entry_counts(result, entry)

    return result


def _trial_numbers_str(instances):
    """Given a list of {"instance": ..., "source": filename} dicts, return a
    parenthesised sorted list of trial numbers extracted from the source filenames,
    e.g. '(3, 11, 17)'.  Returns an empty string if no sources are present."""
    nums = set()
    for entry in instances:
        src = entry.get("source", "")
        if src:
            try:
                nums.add(int(Path(src).stem.split('-')[-1]))
            except (ValueError, IndexError):
                pass
    if not nums:
        return ""
    return "(" + ", ".join(str(n) for n in sorted(nums)) + ")"


def _labels_for_issue_key(key, value):
    """Convert one quality-issue key/value pair from prompt_data into its
    human-readable label(s): issue_registry.issue_label (title case, format names as
    JSON, HTML, CSV, YAML, Markdown, Text, Numbered Text), followed by the trial numbers for
    item- and file-level issues. Old keys (summaries before 2026-11-16) are translated."""
    key = current_issue_key(key)
    if key == "parse-failed":
        # List each failed file individually instead of just the category label.
        return [f"Parsing failed completely for {entry['instance']}"
                for entry in sorted(value, key=lambda e: e.get("instance", ""))]
    label = issue_label(key)
    if issue_level(key) == "set":  # a property of the whole set, not of particular trials
        return [label]
    trial_str = _trial_numbers_str(value)
    return [f"{label} {trial_str}".strip() if trial_str else label]


def _model_quality(quality_data, model):
    """A model's part of _quality.json: under its current key, or the pre-2026-11-16 form
    older summaries use (config.summary_model_keys); {} if neither is present."""
    return next((quality_data[k] for k in summary_model_keys(model) if k in quality_data), {})


def get_cleanup_data_for_trial_key(quality_data, trial_key):
    """
    Return (quality_issues, cleanup_rules) for a specific TrialKey.
    quality_issues: list of human-readable issue strings (empty list if none). Old issue keys
    are translated and retired issues (single-span-tag) skipped (issue_registry).
    cleanup_rules: {rule: number of trials it was applied to} ({} if none; None as the count
    for summaries that list rules without counts).
    quality_data is keyed by abbreviated model name.
    """
    if not quality_data:
        return [], {}

    prompt_data = _model_quality(quality_data, trial_key.model).get(str(trial_key.temperature), {}).get(trial_key.format, {}).get(trial_key.format_hardness, {}).get(trial_key.experiment, {}).get(trial_key.prompt, {})
    if not prompt_data:
        return [], {}

    issues = []

    # Prepend inconsistent format warning if flagged
    if not prompt_data.get("consistentFormat", True):
        issues.append("Inconsistent output format")

    # Non-empty issue lists (skip metadata keys)
    NON_ISSUE_KEYS = {"consistentFormat", "formatIssues", "cleanupRules"}
    for key, value in normalize_issue_keys(prompt_data).items():
        if key in NON_ISSUE_KEYS or not value:
            continue
        issues.extend(_labels_for_issue_key(key, value))

    # cleanupRules is a dict {rule: trial_count} in the current format, or a list in the old format.
    raw = prompt_data.get("cleanupRules", {})
    cleanup_rules = dict(raw) if isinstance(raw, dict) else {rule: None for rule in raw}
    return issues, cleanup_rules


def cleanup_lines(cleanup_rules, trial_count):
    """(partial, full) tooltip lines for a set's cleanup rules, in label order. A rule applied
    to fewer than all of the set's trial_count trials is a quality problem: shown as
    'Extract from <p> tags (14 of 20)' among the quality issues. A rule applied to every trial
    is cleanup only: 'Extract from <p> tags (20)'. A rule without a count shows its label."""
    partial, full = [], []
    for rule, count in sorted(cleanup_rules.items(), key=lambda kv: cleanup_label(kv[0]).lower()):
        label = cleanup_label(rule)
        if count is None:
            full.append(label)
        elif trial_count and count < trial_count:
            partial.append(f"{label} ({count} of {trial_count})")
        else:
            full.append(f"{label} ({count})")
    return partial, full


def get_unique_items_sorted(data):
    """
    Get all unique items (filtered) sorted by total count descending.
    Returns: list of (item, total_count) tuples
    """
    all_items = Counter()

    for ext, entries in data.items():
        # Skip non-file-type entries (like malformedOutput metadata)
        if not isinstance(entries, list):
            continue

        for entry in entries:
            items = entry.get('items', [])
            filtered_items = [item for item in items if not detect_preamble_leak(item)]
            all_items.update(filtered_items)

    # Sort by count descending, then alphabetically
    sorted_items = sorted(all_items.items(), key=lambda x: (-x[1], x[0]))
    return sorted_items


def _build_trial_key_info(items_by_format_model):
    """Build mapping from TrialKey to per-trial-key counters and stats.
    Returns {TrialKey: {...}}."""
    trial_key_info = {}
    for key, value_dict in items_by_format_model.items():
        per_trial_counts = value_dict["per_trial_counts"]

        # Calculate max, min, and sample standard deviation of items per trial
        # (the mean is derived from the counter totals at render time).
        max_items = max(per_trial_counts) if per_trial_counts else 0
        min_items = min(per_trial_counts) if per_trial_counts else 0
        # Sample StDev (n-1) treats the trials as a sample of the model's behaviour;
        # it is undefined for fewer than two trials, so None is stored then.
        stdev_items = statistics.stdev(per_trial_counts) if len(per_trial_counts) > 1 else None

        trial_key_info[key] = {
            "counter": value_dict["counter"],
            "trial_count": value_dict["trial_count"],
            "per_trial_counts": per_trial_counts,
            "max_items": max_items,
            "min_items": min_items,
            "stdev_items": stdev_items,
            "filenames": value_dict.get("filenames", [])
        }
    return trial_key_info


def _compute_x_items_and_max_y(all_items_sorted, trial_key_info):
    """Compute the shared x-axis items (full and display-truncated) and the
    global max Y value used to give every individual plot the same Y range."""
    x_items = [item for item, _ in all_items_sorted]
    # Create display version with truncated names (limit to 15 characters)
    x_items_display = [item[:15] if len(item) > 15 else item for item in x_items]

    all_y_values = []
    for trial_key, info in trial_key_info.items():
        y_values = [info["counter"].get(item, 0) for item in x_items]
        all_y_values.extend(y_values)

    max_y = max(all_y_values) if all_y_values else 1
    return x_items, x_items_display, max_y


def _generate_trial_key_figures(trial_key_info, x_items, x_items_display, max_y):
    """Generate a Plotly bar-chart figure for each TrialKey. Returns
    (figures_html, plot_configs, trial_key_y_values, trial_key_hardness)."""
    figures_html = {}
    plot_configs = []  # Plot data for deferred JavaScript rendering
    trial_key_y_values = {}  # {trial_key_str: [y_values]} -- for dynamic aggregation in JavaScript
    trial_key_hardness = {}  # {trial_key_str: "hard"|"soft"} -- for filtering aggregation by hardness

    for trial_key, info in trial_key_info.items():
        counter = info["counter"]
        y_values = [counter.get(item, 0) for item in x_items]

        # Store for JavaScript dynamic aggregation. Hardness is appended as a
        # trailing segment purely to keep the string unique per TrialKey -- the
        # JS side still reads hardness from trialKeyHardness[trialKeyStr], not
        # by parsing this string, so existing parts[0..4] indexing is unaffected.
        trial_key_str = f"{trial_key.format}|{trial_key.model}|{trial_key.temperature}|{trial_key.experiment}|{trial_key.prompt}|{trial_key.format_hardness}"
        trial_key_y_values[trial_key_str] = y_values
        trial_key_hardness[trial_key_str] = trial_key.format_hardness

        # Build a simple bar chart with fixed Y axis range
        fig = go.Figure(
            data=[go.Bar(
                x=x_items_display,
                y=y_values,
                marker=dict(color=format_color(trial_key.format)),
                hovertemplate='<b>%{x}</b><br>Count: %{y}<extra></extra>',
            )]
        )

        fig.update_layout(
            height=400,
            showlegend=False,
            hovermode='x unified',
            margin=dict(l=10, r=10, t=40, b=30),
            xaxis=dict(tickangle=90),
            yaxis=dict(range=[0, max_y]),
            autosize=True,
            bargap=0.02,
            hoverlabel=dict(font=dict(size=16)),
        )

        chart_id = (
            f"{trial_key.format}-{trial_key.model}-{trial_key.temperature}-"
            f"{trial_key.format_hardness}-{trial_key.experiment}-{trial_key.prompt}"
        ).replace('.', '-').replace('+', '-').replace(' ', '-').replace('_', '-')
        div_id = f"graph-{chart_id}"

        # Collect plot config for deferred JavaScript rendering; embed a bare placeholder div.
        fig_dict = json.loads(fig.to_json())
        plot_configs.append({"divId": div_id, "data": fig_dict["data"], "layout": fig_dict["layout"]})
        figures_html[trial_key] = f'<div id="{div_id}" class="plotly-graph-div" style="height:400px; width:100%;"></div>'

    return figures_html, plot_configs, trial_key_y_values, trial_key_hardness


class FilterValues(NamedTuple):
    """The five independent filter-checkbox dimensions shown in the report's
    header: distinct formats, models, temperatures, experiments, and prompts
    found across the dataset."""
    formats: list
    models: list
    temperatures: list
    experiments: list
    prompts: list


def _build_filter_checkboxes_html(filter_values: FilterValues, format_hardness_values=None):
    """Build the experiment/prompt/format/model/temperature filter-checkbox HTML,
    plus the plots-container opening and aggregated-plot placeholder div."""
    if format_hardness_values is None:
        format_hardness_values = []
    html_content = ""

    # Add experiment checkboxes
    for exp in filter_values.experiments:
        safe_id = exp.replace('.', '-').replace('+', '-').replace(' ', '-').replace('_', '-')
        html_content += f'                <div class="filter-item"><input type="checkbox" id="filter-exp-{safe_id}" class="exp-filter" value="{exp}" checked><label for="filter-exp-{safe_id}">{exp}</label></div>\n'

    html_content += """            </div>
        </div>

        <div class="filter-section">
            <h3>Prompt</h3>
            <div class="filter-row" id="prompt-filters">
"""

    # Add prompt checkboxes
    for prompt in filter_values.prompts:
        safe_id = prompt.replace('.', '-').replace('+', '-').replace(' ', '-').replace('_', '-')
        html_content += f'                <div class="filter-item"><input type="checkbox" id="filter-prompt-{safe_id}" class="prompt-filter" value="{prompt}" checked><label for="filter-prompt-{safe_id}">{prompt}</label></div>\n'

    html_content += """            </div>
        </div>

        <div class="filter-section">
            <h3>Format</h3>
            <div class="filter-row" id="format-filters">
"""

    # Add format checkboxes with format-specific colors
    for fmt in filter_values.formats:
        fmt_color = format_color(fmt)
        html_content += f'                <div class="filter-item"><input type="checkbox" id="filter-format-{fmt}" class="format-filter" value="{fmt}" checked style="border-color: {fmt_color};" data-format="{fmt}" data-color="{fmt_color}"><label for="filter-format-{fmt}">{fmt}</label></div>\n'

    # Add Aggregated as a format option
    html_content += '                <div class="filter-item"><input type="checkbox" id="filter-format-aggregated" class="format-filter agg-toggle" value="aggregated" checked data-format="aggregated"><label for="filter-format-aggregated">Aggregated</label></div>\n'

    html_content += """                <button class="clear-all-btn" data-filter-class="format-filter">Clear All</button>
            </div>
        </div>

        <div class="filter-section">
            <h3>Format Hardness</h3>
            <div class="filter-row" id="format-hardness-filters">
"""

    # Add format hardness checkboxes
    for hardness in format_hardness_values:
        hardness_color = '#d32f2f' if hardness == 'hard' else '#388e3c'
        html_content += f'                <div class="filter-item"><input type="checkbox" id="filter-hardness-{hardness}" class="hardness-filter" value="{hardness}" checked style="border-color: {hardness_color};" data-hardness="{hardness}" data-color="{hardness_color}"><label for="filter-hardness-{hardness}">{hardness.capitalize()}</label></div>\n'

    html_content += """            </div>
        </div>

        <div class="filter-section">
            <h3>Model</h3>
            <div class="filter-row" id="model-filters">
"""

    # Add model checkboxes with model-specific colors
    for model in filter_values.models:
        safe_id = model.replace('.', '-').replace('+', '-').replace(' ', '-')
        model_color = get_model_color(model)
        html_content += f'                <div class="filter-item"><input type="checkbox" id="filter-model-{safe_id}" class="model-filter" value="{model}" checked style="border-color: {model_color};" data-model="{model}" data-color="{model_color}"><label for="filter-model-{safe_id}">{abbreviate_model_name(model)}</label></div>\n'

    html_content += """            </div>
        </div>

        <div class="filter-section">
            <h3>Temperature</h3>
            <div class="filter-row" id="temperature-filters">
"""

    # Add temperature checkboxes
    for temp in filter_values.temperatures:
        safe_id = temp.replace('.', '-').replace(' ', '-')
        html_content += f'                <div class="filter-item"><input type="checkbox" id="filter-temp-{safe_id}" class="temp-filter" value="{temp}" checked><label for="filter-temp-{safe_id}">{temp}</label></div>\n'

    html_content += """            </div>
        </div>
    </div>

    <div id="plots-container">
    <div class="plot-section aggregated-plot-section">
        <div class="plot-title" id="aggregated-title">Aggregated Results</div>
        <div class="plot-wrapper">
            <div id="graph-aggregated" style="height:600px; width:100%;"></div>
        </div>
    </div>
"""
    return html_content


def _build_cleanup_indicator(quality_data, trial_key, trial_count):
    """Build the cleanup indicator span with a rich tooltip: quality problems in bold (quality
    issues, then cleanup rules applied to only some of the set's trial_count trials), then
    the cleanup rules applied to every trial. Always returned: red if quality problems, #555
    if cleanup only, #aaa if nothing to clean."""
    quality_issues, cleanup_rules = get_cleanup_data_for_trial_key(quality_data, trial_key)
    partial_rules, full_rules = cleanup_lines(cleanup_rules, trial_count)
    problems = quality_issues + partial_rules
    if not (problems or full_rules):
        # No cleanup or quality issues: show grayed-out indicator with no tooltip.
        return ' | <span style="color: #aaa; cursor: default;">Cleanup</span>'

    # Each line's text is escaped as it is added: labels can contain '<' ('Items Not In <li>
    # Tags', 'Extract from <p> tags'), which innerHTML would otherwise render as markup.
    # html_mod.escape() is applied again to the assembled HTML for safe embedding in the
    # attribute value; JavaScript's getAttribute() decodes it and innerHTML renders it.
    tooltip_lines = [f'<b>{html_mod.escape(line)}</b>' for line in problems]
    if full_rules:
        if problems:
            tooltip_lines.append('<span style="display:block;margin-top:4px"></span>')
        tooltip_lines.extend(html_mod.escape(line) for line in full_rules)
    tooltip_html = html_mod.escape('<br>'.join(tooltip_lines))
    color = "red" if problems else "#555"
    return (
        f' | <span class="cleanup-indicator" data-tooltip-html="{tooltip_html}"'
        f' style="color: {color}; cursor: default;">Cleanup</span>'
    )


def _build_load_set_button(info, trial_key):
    """Build the clipboard-copy 'Load set' button, using actual filenames when
    recorded or a wildcard pattern as fallback."""
    set_filenames = sorted(info.get("filenames", []))
    if set_filenames:
        load_set_str = "np " + " ".join(set_filenames)
    else:
        # Fallback to wildcard if filenames were not recorded
        # New format: YYYYMMDDHHMMSS-experiment-prompt-hardness-model-tNN-nn.ext
        # Wildcard only the trial number (last two digits before extension)
        abbr_model = abbreviate_model_name(trial_key.model)
        temp_code = "txx" if trial_key.temperature in ("None", None) else f"t{int(float(trial_key.temperature) * 10):02d}"
        file_ext = get_file_extension(trial_key.format)
        hardness_code = "fs" if trial_key.format_hardness == "soft" else "fh"
        load_set_str = f"np *{trial_key.experiment}-{trial_key.prompt}-{hardness_code}-{abbr_model}-{temp_code}-*.{file_ext}"

    return (
        f' | <button '
        f'style="font-size: 0.85em; padding: 2px 8px; cursor: pointer; '
        f'background-color: #4169e1; color: #fff; border: none; border-radius: 4px;" '
        f'title="{load_set_str}" '
        f'onclick="var b=this; navigator.clipboard.writeText(\'{load_set_str}\').then(function(){{'
        f'b.textContent=\'Copied!\'; setTimeout(function(){{b.textContent=\'Load set\';}},1000);}});"'
        f'>Load set</button>'
    )


def _trial_numbers_from_filenames(filenames, fallback_count):
    """Extract trial/iteration numbers (the trailing NN before the extension)
    from a list of result filenames, or fall back to 1..fallback_count if no
    filenames were recorded."""
    if not filenames:
        return list(range(1, fallback_count + 1))
    trials = []
    for i, fn in enumerate(filenames):
        try:
            trials.append(int(Path(fn).stem.split('-')[-1]))
        except (ValueError, IndexError):
            trials.append(i + 1)
    return trials


def _run_date_from_filenames(filenames):
    """Extract the 'YYYY-MM-DD HH:MM' run date from the first filename's
    YYYYMMDDHHMMSS timestamp prefix, or '' if unavailable."""
    if not filenames:
        return ''
    ts = Path(filenames[0]).stem.split('-')[0]
    if len(ts) != 14 or not ts.isdigit():
        return ''
    return f"{ts[:4]}-{ts[4:6]}-{ts[6:8]} {ts[8:10]}:{ts[10:12]}"


def _build_item_counts_button(info, trial_key, fmt_color, model_base_color):
    """Build the 'Show Item Counts' button, embedding per-trial data as JSON
    for the client-side histogram popup."""
    _tc_counts = info["per_trial_counts"]
    _tc_filenames = info.get("filenames", [])
    _tc_trials = _trial_numbers_from_filenames(_tc_filenames, len(_tc_counts))
    _tc_date = _run_date_from_filenames(_tc_filenames)
    _tc_subtitle = '  '.join(p for p in [_tc_date, trial_key.experiment, trial_key.prompt, trial_key.format, trial_key.format_hardness, abbreviate_model_name(trial_key.model), str(trial_key.temperature)] if p)
    _tc_json_escaped = html_mod.escape(json.dumps({
        "trials": _tc_trials,
        "counts": _tc_counts,
        "barColor": fmt_color,
        "borderColor": model_base_color,
        "subtitle": _tc_subtitle,
    }))
    return (
        f' | <button '
        f'style="font-size: 0.85em; padding: 2px 8px; cursor: pointer; '
        f'background-color: #4169e1; color: #fff; border: none; border-radius: 4px;" '
        f'data-trial-counts="{_tc_json_escaped}" '
        f'onmouseover="showItemCountsPopup(this);" onmouseout="_icScheduleHide();" onclick="pinItemCountsPopup(this);"'
        f'>Show Item Counts</button>'
    )


def _build_prompt_tooltip_attr(trial_key, prompt_texts, format_prompts):
    """Build the prompt tooltip attribute: prompt text + double line break +
    format instruction, wrapped at 80 chars with <br> line breaks."""
    fmt, prompt = trial_key.format, trial_key.prompt
    _prompt_body = (prompt_texts or {}).get(prompt, '')
    _fmt_ext = get_file_extension(fmt)
    _fmt_instruction = (format_prompts or {}).get(_fmt_ext, '')
    _tooltip_parts = []
    if _prompt_body:
        _tooltip_parts.append('<br>'.join(textwrap.wrap(_prompt_body, width=80)))
    if _fmt_instruction:
        if _tooltip_parts:
            _tooltip_parts.append('<br><br>')
        _tooltip_parts.append('<br>'.join(textwrap.wrap(_fmt_instruction, width=80)))
    if not _tooltip_parts:
        return ''
    _escaped = html_mod.escape(''.join(_tooltip_parts))
    return f' class="prompt-indicator" data-tooltip-html="{_escaped}"'


def _build_hardness_tooltip_attr(trial_key):
    """Build the hardness tooltip attribute: format instruction for this hardness."""
    _hardness_instruction = get_format_instruction(trial_key.format, trial_key.format_hardness)
    if not _hardness_instruction:
        return ''
    _hardness_escaped = html_mod.escape('<br>'.join(textwrap.wrap(_hardness_instruction, width=80)))
    return f' class="hardness-indicator" data-tooltip-html="{_hardness_escaped}"'


def _format_stdev(stdev_items):
    """Format the per-trial item-count StDev for a plot header; 'n/a' when there
    were fewer than two trials (sample StDev is undefined)."""
    return "n/a" if stdev_items is None else f"{stdev_items:.1f}"


def _build_plot_section_html(trial_key, trial_key_info, figures_html, quality_data, prompt_texts, format_prompts):
    """Build the HTML for one TrialKey's plot section: title (with cleanup/prompt/
    hardness tooltips, load-set button, item-counts button) plus the figure div."""
    model, temp, fmt, format_hardness, exp, prompt = trial_key

    # Get item counts for this specific combination
    info = trial_key_info[trial_key]
    counter = info["counter"]
    total_items = sum(counter.values())
    unique_items = len(counter)
    trial_count = info["trial_count"]
    max_items = info["max_items"]
    min_items = info["min_items"]

    # Get colors
    fmt_color = format_color(fmt)
    model_base_color = get_model_color(model)
    background_color = adjust_color_by_temperature(model_base_color, temp, model)

    # Calculate percentage of unique items and average per trial
    unique_pct = (unique_items / total_items * 100) if total_items > 0 else 0
    avg_per_trial = total_items / trial_count if trial_count > 0 else 0
    stdev_text = _format_stdev(info.get("stdev_items"))

    quality_indicator = _build_cleanup_indicator(quality_data, trial_key, trial_count)
    load_set_button = _build_load_set_button(info, trial_key)
    item_counts_button = _build_item_counts_button(info, trial_key, fmt_color, model_base_color)
    _prompt_tooltip_attr = _build_prompt_tooltip_attr(trial_key, prompt_texts, format_prompts)
    _hardness_tooltip_attr = _build_hardness_tooltip_attr(trial_key)

    # Build HTML title with colored text (three lines)
    # Line 1: Experiment | Prompt | Format (hardness) | Model | Temperature
    # Line 2: Trials | Min | Max | Mean | StDev | Total | Unique
    # Line 3: Cleanup | Load set
    title_html = (
        f'Experiment: <span style="color: #333;">{exp}</span> | '
        f'Prompt: <span style="color: #333;"{_prompt_tooltip_attr}>{prompt}</span> | '
        f'Format: <span style="color: {fmt_color}; font-weight: bold;"{_hardness_tooltip_attr}>{fmt} ({format_hardness})</span> | '
        f'Model: <span style="color: {model_base_color}; font-weight: bold;">{abbreviate_model_name(model)}</span> | '
        f'Temperature: <span style="color: {background_color}; font-weight: bold;">{temp}</span><br>'
        f'Trials: {trial_count} | Min: {min_items} | Max: {max_items} | Mean: {avg_per_trial:.1f} | StDev: {stdev_text} | '
        f'Total: {total_items} | Unique: {unique_items} ({unique_pct:.1f}%)<br>'
        f'{quality_indicator.lstrip(" | ")}{load_set_button}{item_counts_button}'
    )

    return (
        f'        <div class="plot-section" data-format="{fmt}" data-model="{model}" data-temperature="{temp}" data-prompt="{prompt}" data-experiment="{exp}" data-hardness="{format_hardness}">\n'
        f'            <div class="plot-title">{title_html}</div>\n'
        f'            <div class="plot-wrapper" style="background-color: {background_color}; border-color: {model_base_color};">\n'
        + figures_html[trial_key] +
        '            </div>\n'
        '        </div>\n\n'
    )


def generate_html_report_with_filters(items_by_format_model, all_items_sorted, filter_values: FilterValues, output_path, quality_data=None, prompt_texts=None, format_prompts=None):
    """
    Generate individual charts for each TrialKey (model, temperature, format,
    format_hardness, experiment, prompt) combination.
    Wrap each in divs with CSS classes for filtering based on experiment/prompt/format/model/temperature.
    Uses CSS display:none to show/hide based on checkbox selections.
    items_by_format_model: dict with TrialKey keys
    quality_data: dict with quality issues by model/temperature/format (from quality.json)
    """
    if quality_data is None:
        quality_data = {}

    trial_key_info = _build_trial_key_info(items_by_format_model)
    x_items, x_items_display, max_y = _compute_x_items_and_max_y(all_items_sorted, trial_key_info)
    # Generate a figure for each TrialKey.
    # The aggregated plot is rendered entirely by JavaScript after filters are applied.
    figures_html, plot_configs, trial_key_y_values, trial_key_hardness = _generate_trial_key_figures(
        trial_key_info, x_items, x_items_display, max_y)

    # Build HTML with filters
    html_content = _REPORT_HEAD_AND_CSS

    # Extract unique format hardness values directly from the TrialKeys
    format_hardness_values = sorted(set(trial_key.format_hardness for trial_key in trial_key_info.keys()))

    html_content += _build_filter_checkboxes_html(filter_values, format_hardness_values)

    # Group plots by prompt
    plots_by_prompt = defaultdict(list)
    for trial_key in trial_key_info.keys():
        plots_by_prompt[trial_key.prompt].append(trial_key)

    # Get sorted list of unique prompts
    sorted_prompts = sorted(plots_by_prompt.keys())

    # Single column layout - no dynamic CSS needed

    # Add each prompt column with its plots
    for prompt in sorted_prompts:
        html_content += f'    <div class="prompt-column" data-prompt="{prompt}">\n'
        html_content += f'        <div class="prompt-column-header">{prompt}</div>\n'

        # Add all plots for this prompt
        for trial_key in plots_by_prompt[prompt]:
            html_content += _build_plot_section_html(
                trial_key, trial_key_info, figures_html, quality_data, prompt_texts, format_prompts)

        html_content += '    </div>\n\n'

    html_content += _build_report_footer(x_items_display, trial_key_y_values, max_y, plot_configs, trial_key_hardness)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)


REPORT_FILENAME = 'report.html'


def _default_report_path(input_path, experiment):
    """Report named after its results file (..._results.json -> ..._report.html). For a
    legacy results.json: report.html, or report_{experiment}.html with --experiment."""
    if input_path.name == RESULTS_FILENAME and experiment:
        return input_path.with_name(f'report_{experiment}.html')
    return companion_path(input_path, REPORT_FILENAME)


def _resolve_paths(experiment, input, output, target):
    """Resolve the effective input/output paths for the CLI. The default input is the
    newest <experiment>_<stamp>_results.json in target (for --experiment if given), else a
    legacy target/results.json; None if neither exists. The default output is named after
    the input (see _default_report_path). -i/--input and -o/--output override."""
    if input is None:
        input = find_results_file(Path(target), experiment)
        if input is None:
            return None, None
        click.echo(f"Using newest results file: {input}")
    input = Path(input)
    return input, Path(output) if output else _default_report_path(input, experiment)


def _load_quality_data(input_path):
    """Load the quality file from the same summarize run as input_path, if it exists."""
    quality_path = companion_path(input_path, QUALITY_FILENAME)
    if not quality_path.exists():
        click.echo(f"Quality data not found: {quality_path} (run summarize --analysis to generate)")
        return {}
    click.echo(f"Loading quality data from {quality_path}...")
    return load_results_json(quality_path)


def _extract_filter_values(data) -> FilterValues:
    """Scan every entry for the distinct format/model/temperature/experiment/
    prompt values used to build the report's filter checkboxes. Each list is sorted."""
    formats, models, temperatures, experiments, prompts = set(), set(), set(), set(), set()
    for ext, entries in data.items():
        # Skip non-file-type entries (like malformedOutput metadata)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            metadata = entry.get('metadata', {})
            formats.add(metadata.get('format', 'unknown'))
            models.add(metadata.get('model', 'unknown'))
            temperatures.add(str(metadata.get('temperature', 'default')))
            experiments.add(metadata.get('experiment', 'unknown'))
            prompts.add(metadata.get('prompt', 'unknown'))
    return FilterValues(sorted(formats), sorted(models), sorted(temperatures), sorted(experiments), sorted(prompts))


def _filter_data_by_experiment(data, experiment):
    """Return a copy of `data` containing only entries for one experiment."""
    filtered_data = {}
    for ext, entries in data.items():
        if not isinstance(entries, list):
            filtered_data[ext] = entries
            continue
        filtered_entries = [
            entry for entry in entries
            if entry.get('metadata', {}).get('experiment', '') == experiment
        ]
        if filtered_entries:
            filtered_data[ext] = filtered_entries
    return filtered_data


def _load_format_prompts(script_dir):
    """Load formats.json for format instructions (keyed by extension, e.g. 'html', 'json')."""
    formats_json_path = script_dir / 'formats.json'
    if not formats_json_path.exists():
        return {}
    formats_data = json.loads(formats_json_path.read_text(encoding='utf-8'))
    return {k: v.get('prompt', '') for k, v in formats_data.items()}


def _load_prompt_texts(script_dir, prompts):
    """Load the .prompt file text for each discovered prompt name."""
    prompt_texts = {}
    for prompt_name in prompts:
        prompt_file = script_dir / f'{prompt_name}.prompt'
        if prompt_file.exists():
            prompt_texts[prompt_name] = prompt_file.read_text(encoding='utf-8').strip()
    return prompt_texts


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option('--experiment', type=str, default=None,
              help='Experiment to report on: reads its newest <experiment>_<stamp>_results.json and keeps only its trials')
@click.option('-t', '--target', type=click.Path(file_okay=False, path_type=Path),
              default=DEFAULT_TARGET_DIR, show_default=True,
              help='Folder holding summarize.py output (*_results.json, *_quality.json); the report is written there too')
@click.option('-i', '--input', type=str, default=None,
              help='Override input file path (default: newest *_results.json in TARGET, else TARGET/results.json)')
@click.option('-o', '--output', type=str, default=None,
              help='Override output file path (default: the results file name with _report.html for _results.json)')
def main(experiment, target, input, output):
    """Generate HTML report with bar charts from experiment results"""
    input_path, output_path = _resolve_paths(experiment, input, output, target)
    if input_path is None:
        wanted = f"{experiment}_*_results.json" if experiment else "*_results.json or results.json"
        click.echo(format_error("generate_report", f"No results file ({wanted}) found in {target}"), err=True)
        sys.exit(1)

    if not input_path.exists():
        click.echo(format_error("generate_report", f"Input file not found: {input_path}"), err=True)
        sys.exit(1)

    try:
        click.echo(f"Loading {input_path}...")
        data = load_results_json(input_path)
        quality_data = _load_quality_data(input_path)

        filter_values = _extract_filter_values(data)
        click.echo(f"Found formats: {', '.join(filter_values.formats)}")
        click.echo(f"Found models: {', '.join(filter_values.models)}")
        click.echo(f"Found temperatures: {', '.join(filter_values.temperatures)}")
        click.echo(f"Found experiments: {', '.join(filter_values.experiments)}")
        click.echo(f"Found prompts: {', '.join(filter_values.prompts)}")

        if experiment:
            click.echo(f"Filtering for experiment: {experiment}")
            data = _filter_data_by_experiment(data, experiment)

        script_dir = Path(__file__).parent
        format_prompts = _load_format_prompts(script_dir)
        prompt_texts = _load_prompt_texts(script_dir, filter_values.prompts)

        click.echo("Aggregating items by format and model...")
        items_by_format_model = aggregate_items_by_format_and_model(data)

        click.echo("Sorting items...")
        all_items_sorted = get_unique_items_sorted(data)
        click.echo(f"Found {len(all_items_sorted)} unique items (after filtering preambles)")

        click.echo(f"Writing report to {output_path}...")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        generate_html_report_with_filters(items_by_format_model, all_items_sorted, filter_values, str(output_path), quality_data, prompt_texts=prompt_texts, format_prompts=format_prompts)

        click.echo(f"Success. Report generated at {output_path}")

    except Exception as e:
        click.echo(format_error("generate_report", str(e)), err=True)
        sys.exit(1)


if __name__ == '__main__':
    main()