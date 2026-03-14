import React, { useState, useEffect, useRef } from 'react';
import {
    Activity, LayoutDashboard, ListTodo, PlusSquare, Database,
    Settings, Filter, Download,
    Info, ChevronRight, ChevronLeft, Globe, Layers, Maximize2,
    TrendingUp, Box, Moon, Sun, Satellite, X, AlertCircle,
    Cpu, Command, Calendar, Play, Terminal, Plus, CheckCircle2, XCircle, Square, Trash2, RefreshCw
} from 'lucide-react';
import maplibregl from 'maplibre-gl';
import 'maplibre-gl/dist/maplibre-gl.css';
import Compare from '@maplibre/maplibre-gl-compare';
import '@maplibre/maplibre-gl-compare/dist/maplibre-gl-compare.css';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip as ChartTooltip, ResponsiveContainer, ReferenceLine, Legend } from 'recharts';
import * as api from './api';

// Default color classification (RdBu diverging)
const DEFAULT_COLOR_CLASSES = [
    { break: -20, color: '#d73027' },
    { break: -10, color: '#f46d43' },
    { break: -3,  color: '#fee090' },
    { break: 3,   color: '#abd9e9' },
    { break: 10,  color: '#74add1' },
    { break: 20,  color: '#313695' },
];

// --- Parameter Grouping Definition ---
const PARAMETER_GROUPS = [
    {
        title: "Global Settings",
        icon: Globe,
        fields: [
            { key: "PROJECT_NAME", label: "Project Name", desc: "Unique identifier for the processing project.", type: "text" },
            {
                key: "ITYPE", label: "Sensor Type", desc: "Input satellite sensor: 1 = Sentinel-1, 2 = TerraSAR-X, 3 = Capella.",
                type: "select", options: [{ label: "Sentinel-1 (S1)", value: 1 }, { label: "TerraSAR-X (TSX)", value: 2 }, { label: "Capella", value: 3 }]
            },
            { key: "imagery_root", label: "Imagery Root", desc: "Root directory where raw SAR imagery is stored (e.g. D:/data/imagery/).", type: "text" },
            {
                key: "ENGINE", label: "Engine", desc: "Processing engine to use (e.g., PYTHON, MATLAB).",
                type: "select", options: ["PYTHON", "MATLAB"]
            },
            {
                key: "STAMPS", label: "Processing Mode", desc: "StaMPS processing mode (e.g., NORMAL, PSDS).",
                type: "select", options: ["NORMAL", "PSDS"]
            },
            {
                key: "OOBJ", label: "Processing Object", desc: "Processing object type.",
                type: "select", options: ["normal", "earthquake", "volcanoes", "bridges", "landslides"]
            },
            {
                key: "MASK", label: "Mask Layer", desc: "Mask layer for processing.",
                type: "text"
            },
            {
                key: "FORCED_POINTS", label: "Pre-defined CR Points", desc: "CR points to extract from the image.",
                type: "text"
            },
        ]
    },
    {
        title: "Manager (SNAP2STAMPS)",
        icon: Layers,
        fields: [
            { key: "TOKEN", label: "Data Access Token", desc: "Earthdata login token for downloading DEM/Orbit data.", type: "password" },
            {
                key: "DOWNLOAD_RANGE", label: "Download Time Window", desc: "Date range [Start, End] for data acquisition.",
                type: "date_range"
            },
            { key: "BBOX", label: "Spatial Coverage", desc: "Region of Interest [min_lon, min_lat, max_lon, max_lat].", type: "text" },
            {
                key: "DIRECTION", label: "Orbit Direction", desc: "Orbit direction for data search.",
                type: "select", options: [{ label: "Dual (Both)", value: "" }, { label: "DESCENDING", value: "DESCENDING" }, { label: "ASCENDING", value: "ASCENDING" }]
            },
            { key: "FRAME", label: "Frame Number", desc: "Sentinel-1 Frame ID(s).", type: "text" },
            {
                key: "IW1", label: "Sub-swath", desc: "Target sub-swath (e.g., IW1, IW2).",
                type: "select", options: ["IW1", "IW2", "IW3"]
            },
            {
                key: "MAX_DATE", label: "Max Date", desc: "Processing cutoff date.",
                type: "select", options: [1, 2, 3, 4]
            },
            { key: "MASTER", label: "Master Date", desc: "Specific master date (YYYYMMDD). Leave specific or null for auto.", type: "text" },
            { key: "MAX_PERP", label: "Max Baseline", desc: "Maximum perpendicular baseline threshold (m).", type: "number" },
            { key: "DA", label: "Amplitude Dispersion", desc: "Threshold for amplitude dispersion (0-1).", type: "number" },
            { key: "PROCESS_RANGE", label: "Process Range", desc: "Subset range for processing.", type: "text" },
            { key: "TILE_OVERLAP_RATE", label: "Tile Overlap", desc: "Overlap percentage between processing tiles.", type: "number" },
            {
                key: "REEST", label: "Re-select Master", desc: "Flag for re-estimating baselines.",
                type: "boolean", mapTrue: 1, mapFalse: 0
            },
            {
                key: "RENEW", label: "New Coregistration & Interferogram", desc: "Force renew existing Coregistration & Interferogram.",
                type: "boolean", mapTrue: 1, mapFalse: 0
            },
        ]
    },
    {
        title: "TomoSAR-integrated",
        icon: Database,
        fields: [
            {
                key: "TOMO_TYPE", label: "TomoSAR Processing Mode", desc: "True = PSDS Ministack, False = PSDS Fullframe.",
                type: "boolean", mapTrue: 1, mapFalse: 0
            },
            {
                key: "UNIFIED", label: "Full-frame / Mini-stack", desc: "Unified processing flag.",
                type: "boolean", mapTrue: 1, mapFalse: 0
            },
            { key: "MSIZE", label: "Mini-stack Size", desc: "Size of mini-stacks for processing.", type: "number" }
        ]
    },
    {
        title: "StaMPS: Steps 1-4 (PS Selection)",
        icon: Cpu,
        fields: [
            { key: "filter_grid_size", label: "Step 2: Filter Grid", desc: "Grid size for spatial filtering.", type: "number" },
            {
                key: "quick_est_gamma_flag", label: "Step 2: Quick Gamma Estimation", desc: "Fast estimation of coherence.",
                type: "boolean", mapTrue: "y", mapFalse: "n"
            },
            {
                key: "select_method", label: "Step 3: PS Selection Method", desc: "Method for pixel selection.",
                type: "select", options: ["PERCENT", "DENSITY"]
            },
            { key: "percent_rand", label: "Step 3: Percent Random", desc: "Percentage of random pixels (for PERCENT method).", type: "number" },
            { key: "density_rand", label: "Step 3: Density Random", desc: "Pixel density (for DENSITY method).", type: "number" },
            { key: "gamma_change_convergence", label: "Step 4: Gamma Convergence Change", desc: "Convergence threshold for phase stability.", type: "number" },
        ]
    },
    {
        title: "StaMPS: Steps 5-8 (Unwrapping)",
        icon: Settings,
        fields: [
            { key: "merge_resample_size", label: "Step 5: Resample Size", desc: "Grid size for merging results.", type: "number" },
            { key: "goldfilt_flag", label: "Step 6: Apply Goldstein Filter", desc: "Enable Goldstein phase filtering.", type: "boolean" },
            {
                key: "unwrap_method", label: "Step 6: Unwrap Method", desc: "Algorithm used for phase unwrapping.",
                type: "select", options: ["SNAPHU", "IRLS", "Refine IRLS"]
            },
            { key: "unwrap_grid_size", label: "Step 6: Unwrap Grid Size", desc: "Grid size for unwrapping.", type: "number" },
            { key: "unwrap_time_win", label: "Step 6: Unwrap Time Window", desc: "Time window for smoothing in unwrapping.", type: "number" },
            {
                key: "scla_deramp", label: "Step 7: SCLA Deramp", desc: "Deramping in Spatially Correlated Look Angle error.",
                type: "boolean", mapTrue: "y", mapFalse: "n"
            },
            {
                key: "subtr_tropo", label: "Step 7: Tropo Correction", desc: "Subtract tropospheric delay.",
                type: "boolean", mapTrue: "y", mapFalse: "n"
            },
        ]
    },
    {
        title: "CRLink Phase",
        icon: Command,
        fields: [
            { key: "NROVERS", label: "No. of Rovers", desc: "Number of GNSS rovers in the project.", type: "number" },
        ]
    }
];

// Defined pipeline stages
const PIPELINE_STRUCTURE = [
    {
        id: 'manager_phase',
        label: 'Manager',
        icon: Layers,
        desc: 'Preprocessing & SBAS',
        substeps: [
            { id: 'initialize_run', label: 'Initialize Project' },
            { id: 'download_run', label: 'Download Data' },
            { id: 'master_split_run', label: 'Split Master' },
            { id: 'slave_split_run', label: 'Split Slave' },
            { id: 'master_select_run', label: 'Select Master' },
            { id: 'coreg_ifg_run', label: 'Coreg & Ifg' },
            { id: 'stamps_export_run', label: 'Export to StaMPS' },
            { id: 'stamps_prep_run', label: 'StaMPS Preparation' },
        ]
    },
    {
        id: 'stamps_run',
        label: 'StaMPS',
        icon: Cpu,
        desc: 'PSI Processing',
        isTopLevel: true
    },
    {
        id: 'crlink_run',
        label: 'CR Link',
        icon: Activity,
        desc: 'Result Connection',
        isTopLevel: true
    }
];

// --- Custom Components ---
const CustomDatePicker = ({ value, onChange, placeholder }: { value: string, onChange: (val: string) => void, placeholder: string }) => {
    const [isOpen, setIsOpen] = useState(false);
    const [viewDate, setViewDate] = useState(new Date());
    const containerRef = useRef<HTMLDivElement>(null);

    useEffect(() => {
        const handleClickOutside = (event: MouseEvent) => {
            if (containerRef.current && !containerRef.current.contains(event.target as Node)) {
                setIsOpen(false);
            }
        };
        document.addEventListener("mousedown", handleClickOutside);
        return () => document.removeEventListener("mousedown", handleClickOutside);
    }, []);

    useEffect(() => {
        if (isOpen && value && value.length === 8) {
            const y = parseInt(value.substring(0, 4));
            const m = parseInt(value.substring(4, 6)) - 1;
            const d = parseInt(value.substring(6, 8));
            const date = new Date(y, m, d);
            if (!isNaN(date.getTime())) setViewDate(date);
        }
    }, [isOpen, value]);

    const handlePrevMonth = () => setViewDate(new Date(viewDate.getFullYear(), viewDate.getMonth() - 1, 1));
    const handleNextMonth = () => setViewDate(new Date(viewDate.getFullYear(), viewDate.getMonth() + 1, 1));

    const handleSelectDate = (day: number) => {
        const selected = new Date(viewDate.getFullYear(), viewDate.getMonth(), day);
        const y = selected.getFullYear();
        const m = String(selected.getMonth() + 1).padStart(2, '0');
        const d = String(selected.getDate()).padStart(2, '0');
        onChange(`${y}${m}${d}`);
        setIsOpen(false);
    };

    const daysInMonth = new Date(viewDate.getFullYear(), viewDate.getMonth() + 1, 0).getDate();
    const firstDay = new Date(viewDate.getFullYear(), viewDate.getMonth(), 1).getDay();
    const days = [];
    for (let i = 0; i < firstDay; i++) days.push(null);
    for (let i = 1; i <= daysInMonth; i++) days.push(i);

    return (
        <div className="relative w-1/2" ref={containerRef}>
            <div className="relative">
                <input
                    type="text"
                    className="w-full bg-black/20 border border-white/10 rounded-lg pl-8 pr-3 py-1.5 text-gray-200 focus:outline-none focus:border-blue-500/50 font-mono text-xs uppercase"
                    placeholder={placeholder}
                    value={value || ''}
                    onChange={(e) => onChange(e.target.value)}
                    onFocus={() => setIsOpen(true)}
                />
                <Calendar className="absolute left-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-gray-500" />
            </div>
            {isOpen && (
                <div className="absolute top-full left-0 mt-2 w-56 bg-[#1a1b26] border border-white/10 rounded-xl shadow-2xl z-[100] p-3">
                    <div className="flex items-center justify-between mb-3">
                        <button onClick={handlePrevMonth} className="p-1 hover:bg-white/10 rounded-lg text-gray-400"><ChevronLeft className="w-3.5 h-3.5" /></button>
                        <span className="font-bold text-gray-200 text-xs">{viewDate.toLocaleString('default', { month: 'long', year: 'numeric' })}</span>
                        <button onClick={handleNextMonth} className="p-1 hover:bg-white/10 rounded-lg text-gray-400"><ChevronRight className="w-3.5 h-3.5" /></button>
                    </div>
                    <div className="grid grid-cols-7 gap-1">
                        {days.map((day, i) => (
                            <button
                                key={i}
                                disabled={!day}
                                onClick={() => day && handleSelectDate(day)}
                                className={`h-6 w-6 rounded text-xs ${!day ? 'invisible' : (value && parseInt(value.substring(6, 8)) === day ? 'bg-blue-600 text-white' : 'text-gray-300 hover:bg-white/10')}`}
                            >
                                {day}
                            </button>
                        ))}
                    </div>
                </div>
            )}
        </div>
    );
};

const Tooltip = ({ children, text, position = 'bottom' }: { children: React.ReactNode, text: string, position?: 'top' | 'bottom' | 'left' | 'right' }) => {
    const posClasses = {
        top: 'bottom-full left-1/2 -translate-x-1/2 mb-2',
        bottom: 'top-full left-1/2 -translate-x-1/2 mt-2',
        left: 'right-full top-1/2 -translate-y-1/2 mr-2',
        right: 'left-full top-1/2 -translate-y-1/2 ml-2'
    };

    return (
        <div className="group relative">
            {children}
            <div className={`absolute ${posClasses[position]} px-2.5 py-1 bg-gray-900 text-white text-xs font-black uppercase tracking-widest rounded-lg opacity-0 group-hover:opacity-100 transition-all pointer-events-none z-[500] border border-white/10 shadow-2xl whitespace-nowrap scale-95 group-hover:scale-100 backdrop-blur-md`}>
                {text}
                <div className={`absolute w-1.5 h-1.5 bg-gray-900 border-white/10 rotate-45 ${position === 'top' ? 'bottom-[-4px] left-1/2 -translate-x-1/2 border-b border-r' :
                    position === 'bottom' ? 'top-[-4px] left-1/2 -translate-x-1/2 border-t border-l' :
                        position === 'left' ? 'right-[-4px] top-1/2 -translate-y-1/2 border-t border-r' :
                            'left-[-4px] top-1/2 -translate-y-1/2 border-b border-l'
                    }`} />
            </div>
        </div>
    );
};

// --- Constants ---
// Suppress noisy Recharts warnings
const originalWarn = console.error;
console.error = (...args) => {
    if (typeof args[0] === 'string' && /defaultProps/.test(args[0])) return;
    originalWarn(...args);
};


function App() {
    const [activeTab, setActiveTab] = useState('dashboard');
    const [status, setStatus] = useState('IDLE');
    const [queueStatus, setQueueStatus] = useState(false);
    const [tasks, setTasks] = useState<any[]>([]);
    const [config, setConfig] = useState<any>({ in: {}, control: {} });
    const [error, setError] = useState<string | null>(null);
    const [viewTaskLogs, setViewTaskLogs] = useState<string | null>(null);
    const [taskLogContent, setTaskLogContent] = useState<string[]>([]);
    const [contextMenu, setContextMenu] = useState<{ x: number, y: number, taskId: string | null }>({ x: 0, y: 0, taskId: null });
    const [filterStart, setFilterStart] = useState("");
    const [filterEnd, setFilterEnd] = useState("");
    const [taskSearch, setTaskSearch] = useState("");
    const [currentPage, setCurrentPage] = useState(1);
    const [pageSize, setPageSize] = useState(10);
    const [presets, setPresets] = useState<{name: string, config: any}[]>([]);
    const [showPresetMenu, setShowPresetMenu] = useState(false);
    const presetMenuRef = useRef<HTMLDivElement>(null);
    const [builderTab, setBuilderTab] = useState<string>('pipeline');
    const [colorClasses, setColorClasses] = useState<{break: number, color: string}[]>(DEFAULT_COLOR_CLASSES);

    // Data Analysis State
    const [dataFiles, setDataFiles] = useState<any[]>([]);
    const [selectedFile, setSelectedFile] = useState<string | null>(null);
    const [searchQuery, setSearchQuery] = useState("");
    const selectedFileRef = useRef<string | null>(null);
    const [mapPoints, setMapPoints] = useState<any[]>([]);
    const [loadingData, setLoadingData] = useState(false);
    const [selectedPoint, setSelectedPoint] = useState<any>(null);
    const [tsData, setTsData] = useState<any[]>([]);
    const [loadingTs, setLoadingTs] = useState(false);
    const [basemap, setBasemap] = useState<'dark' | 'light' | 'satellite'>('dark');
    const [vFilter, setVFilter] = useState<[number, number]>([-50, 50]);
    const [vFilterBounds, setVFilterBounds] = useState<[number, number]>([-50, 50]);
    const [is3D, setIs3D] = useState(false);
    const [compareMode, setCompareMode] = useState(false);
    const [comparisonPoints, setComparisonPoints] = useState<any[]>([]);
    const [dashboardStats, setDashboardStats] = useState<any>(null);
    const [anomaliesFound, setAnomaliesFound] = useState(0);
    const [profileMode, setProfileMode] = useState(false);
    const [profilePoints, setProfilePoints] = useState<any[]>([]);
    const [profileDate, setProfileDate] = useState('VLOS');
    const [showDatasets, setShowDatasets] = useState(true);
    const [mapVisible, setMapVisible] = useState(true);

    // STAC & Advanced Features State
    const [stacResults, setStacResults] = useState<any[]>([]);
    const [searchingStac, setSearchingStac] = useState(false);
    const [showStacPanel, setShowStacPanel] = useState(false);
    const [playbackDate] = useState<string | null>('2024-01-01');
    const [isPlaying, setIsPlaying] = useState(false);
    const [showAnnotations, setShowAnnotations] = useState(false);
    const [isSwipeMode, setIsSwipeMode] = useState(false);
    const [showVelocityEngine, setShowVelocityEngine] = useState(true);
    const [stacQuery, setStacQuery] = useState({ collection: 'sentinel-2-l2a', date: '' });


    const taskLogsEndRef = useRef<HTMLDivElement>(null);

    // --- API Interactions ---
    const refreshStatus = async () => {
        try {
            const res = await api.getStatus();
            setStatus(res.data.status);
            setQueueStatus(res.data.queue_running);
        } catch (err) { console.error(err); setStatus('OFFLINE'); }
    };

    const refreshQueue = async () => {
        try {
            const res = await api.getQueue({ start: filterStart, end: filterEnd });
            setTasks(res.data.tasks);
        } catch (err) { console.error(err); }
    };

    const loadDashboard = async () => {
        try {
            const res = await api.getDashboardStats();
            setDashboardStats(res.data);
        } catch (err) { console.error(err); }
    };

    const loadSettings = async () => {
        try {
            const res = await api.getConfig();
            setConfig(res.data);
        } catch (err) { setError("Failed to load settings"); }
    };

    useEffect(() => {
        loadSettings();
        refreshStatus();
        refreshQueue();
        loadDashboard();
        const stored = localStorage.getItem('vinsar_presets');
        if (stored) { try { setPresets(JSON.parse(stored)); } catch { } }
        const intv = setInterval(() => {
            refreshStatus();
            refreshQueue();
            if (activeTab === 'dashboard') loadDashboard();
        }, 3000);
        return () => clearInterval(intv);
    }, [activeTab, filterStart, filterEnd]);

    const savePreset = () => {
        const name = prompt("Preset name:");
        if (!name) return;
        const updated = [...presets.filter(p => p.name !== name), { name, config }];
        setPresets(updated);
        localStorage.setItem('vinsar_presets', JSON.stringify(updated));
    };

    const loadPreset = (preset: {name: string, config: any}) => {
        setConfig(preset.config);
        setShowPresetMenu(false);
    };

    const deletePreset = (name: string) => {
        const updated = presets.filter(p => p.name !== name);
        setPresets(updated);
        localStorage.setItem('vinsar_presets', JSON.stringify(updated));
    };

    useEffect(() => {
        const handleClick = (e: MouseEvent) => {
            if (presetMenuRef.current && !presetMenuRef.current.contains(e.target as Node)) setShowPresetMenu(false);
        };
        document.addEventListener('mousedown', handleClick);
        return () => document.removeEventListener('mousedown', handleClick);
    }, []);

    // --- Actions ---
    const pushTask = async () => {
        try {
            const ctrl = { ...config.control };
            const substeps = PIPELINE_STRUCTURE[0].substeps;
            if (substeps && substeps.some((s: any) => ctrl[s.id])) ctrl['manager_run'] = true;
            await api.addTask({ ...config, control: ctrl });
            refreshQueue();
            setActiveTab('queue');
        } catch (err: any) { setError(err.message || "Push failed"); }
    };

    const toggleStep = (key: string) => {
        setConfig((prev: any) => ({
            ...prev,
            control: { ...prev.control, [key]: !prev.control[key] }
        }));
    };

    const updateInValue = (key: string, val: any) => {
        setConfig((prev: any) => ({
            ...prev,
            in: { ...prev.in, [key]: val }
        }));
    };

    const runTaskNow = async (id: string) => { try { await api.runTask(id); refreshQueue(); } catch (e: any) { setError(e.message); } };
    const stopTask = async (id: string) => { try { await api.cancelTask(id); refreshQueue(); } catch (e: any) { setError(e.message); } };
    const removeTask = async (id: string) => { if (confirm("Delete?")) try { await api.deleteTask(id); refreshQueue(); } catch (e: any) { setError(e.message); } };

    const showLogs = async (id: string) => {
        setViewTaskLogs(id);
        setTaskLogContent([]);
        try {
            const res = await api.getTaskLogs(id);
            setTaskLogContent(res.data.logs);
        } catch (e) { console.error(e); }
    };

    useEffect(() => {
        if (!viewTaskLogs) return;
        const es = new EventSource(`/api/logs/stream/${viewTaskLogs}`);
        es.onmessage = (e) => {
            const d = JSON.parse(e.data);
            if (d.log) setTaskLogContent(p => [...p, d.log]);
        };
        return () => es.close();
    }, [viewTaskLogs]);

    useEffect(() => { taskLogsEndRef.current?.scrollIntoView({ behavior: 'smooth' }); }, [taskLogContent]);

    // --- Data Handlers ---
    const loadAnalysisFiles = async () => { try { const res = await api.getDataFiles(); setDataFiles(res.data.files || []); } catch (e) { console.error(e); setDataFiles([]); } };
    const loadMapData = async (path: string) => {
        setSelectedFile(path);
        selectedFileRef.current = path;
        setLoadingData(true);
        setSelectedPoint(null);
        try {
            const res = await api.loadData(path);
            const pts = res.data.points || [];
            setMapPoints(pts);
            setAnomaliesFound(res.data.anomalies_found || 0);
            // Auto-reset vFilter to actual data range so no points are hidden
            if (pts.length > 0) {
                const vlosVals = pts.map((p: any) => parseFloat(p.VLOS ?? p.vlos ?? 0)).filter((v: number) => isFinite(v));
                if (vlosVals.length > 0) {
                    const vMin = Math.floor(Math.min(...vlosVals));
                    const vMax = Math.ceil(Math.max(...vlosVals));
                    setVFilter([vMin, vMax]);
                    setVFilterBounds([vMin, vMax]);
                }
            }
        } catch (e) { setError("Load map failed"); }
        finally { setLoadingData(false); }
    };

    const inspectPoint = async (pt: any) => {
        console.log("DEBUG: inspectPoint called with:", pt);
        setSelectedPoint(pt);
        setLoadingTs(true);
        const path = selectedFileRef.current;
        console.log("DEBUG: inspectPoint path from ref:", path);

        if (!path) {
            console.error("inspectPoint: No file selected in ref!");
            setLoadingTs(false);
            return;
        }
        try {
            console.log(`DEBUG: Fetching timeseries for ${pt.CODE} using path ${path}`);
            const res = await api.getTimeseries(path, pt.CODE);
            console.log("DEBUG: getTimeseries response:", res.data);
            setTsData(res.data.timeseries || []);
            setSelectedPoint((prev: any) => ({ ...prev, ...res.data }));
        } catch (e: any) {
            console.error("DEBUG: getTimeseries error:", e);
            setError("Failed to fetch timeseries data");
        }
        finally { setLoadingTs(false); }
    };

    useEffect(() => { if (activeTab === 'analysis') loadAnalysisFiles(); }, [activeTab]);

    const exportGeoJSON = () => {
        if (!mapPoints || mapPoints.length === 0) { setError("No data loaded to export."); return; }
        const geojson = {
            type: "FeatureCollection",
            features: mapPoints.map((pt: any) => ({
                type: "Feature",
                geometry: { type: "Point", coordinates: [pt.LON ?? pt.lon, pt.LAT ?? pt.lat] },
                properties: { ...pt }
            }))
        };
        const blob = new Blob([JSON.stringify(geojson, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `${selectedFile ? selectedFile.split(/[\\/]/).pop()?.replace('.csv', '') : 'export'}.geojson`;
        a.click();
        URL.revokeObjectURL(url);
    };

    const handleStacSearch = async () => {
        setSearchingStac(true);
        try {
            const res = await fetch('https://earth-search.aws.element84.com/v1/search', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    collections: [stacQuery.collection],
                    limit: 12,
                    sortby: [{ field: 'properties.datetime', direction: 'desc' }]
                })
            });
            const data = await res.json();
            setStacResults(data.features || []);
        } catch (e) { console.error(e); setError("STAC Engine Offline"); }
        finally { setSearchingStac(false); }
    };

    return (
        <div className="flex h-screen bg-[#0b0c14] text-gray-100 overflow-hidden font-sans">
            {/* Sidebar */}
            <aside className="w-16 lg:w-48 bg-[#0d0e1a] border-r border-white/5 flex flex-col items-center py-6 z-30 shadow-2xl">
                <div className="flex items-center gap-3 mb-10 group px-4">
                    <div className="w-8 h-8 rounded-xl bg-blue-600 flex items-center justify-center shadow-lg shadow-blue-500/30 group-hover:rotate-12 transition-transform cursor-pointer">
                        <Activity className="text-white w-4 h-4" />
                    </div>
                    <span className="text-lg font-black tracking-tighter hidden lg:block uppercase bg-gradient-to-r from-white to-gray-500 bg-clip-text text-transparent">VINSAR</span>
                </div>

                <nav className="w-full px-3 space-y-2">
                    {[
                        { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
                        { id: 'queue', label: 'Task Queue', icon: ListTodo },
                        { id: 'builder', label: 'Task Builder', icon: PlusSquare },
                        { id: 'analysis', label: 'Analysis', icon: Database },
                    ].map((item) => (
                        <button
                            key={item.id}
                            onClick={() => setActiveTab(item.id)}
                            className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-xl transition-all group relative ${activeTab === item.id ? 'bg-blue-600/10 text-blue-400' : 'text-gray-500 hover:text-white hover:bg-white/5'}`}
                        >
                            {activeTab === item.id && <div className="absolute left-0 w-1 h-5 bg-blue-500 rounded-r-full" />}
                            <item.icon className={`w-4 h-4 transition-transform ${activeTab === item.id ? 'scale-110' : 'group-hover:scale-110'}`} />
                            <span className="text-xs font-black tracking-widest uppercase hidden lg:block">{item.label}</span>
                        </button>
                    ))}
                </nav>

                <div className="mt-auto w-full px-4 mb-4">
                    <div className="p-3 rounded-2xl bg-white/2 border border-white/5 hidden lg:block backdrop-blur-xl">
                        <div className="flex items-center gap-3 mb-2">
                            <div className="relative">
                                <div className={`absolute inset-0 rounded-full blur-[2px] ${queueStatus ? 'bg-green-500/50 animate-pulse' : 'bg-gray-500/20'}`} />
                                <span className={`relative block w-2 h-2 rounded-full ${queueStatus ? 'bg-green-500' : 'bg-gray-500'}`} />
                            </div>
                            <span className="text-xs uppercase font-black tracking-tighter text-gray-400">System {queueStatus ? 'Active' : 'Idle'}</span>
                        </div>
                        <div className="text-xs font-mono text-gray-600 truncate">{status}</div>
                    </div>
                </div>
            </aside>

            {/* Content Area */}
            <main className="flex-1 flex flex-col relative overflow-hidden">
                <div className="flex-1 p-6 overflow-y-auto scrollbar-hide relative z-10 w-full">
                    <div className="w-full h-full flex flex-col">
                        {error && (
                            <div className="mb-6 bg-red-500/10 border border-red-500/20 text-red-400 p-4 rounded-2xl flex items-center justify-between">
                                <div className="flex items-center gap-3"><AlertCircle className="w-5 h-5" /> {error}</div>
                                <button onClick={() => setError(null)} className="text-xs font-bold uppercase hover:underline">Dismiss</button>
                            </div>
                        )}

                        {activeTab === 'dashboard' && (
                            <div className="space-y-6 animate-in fade-in duration-700 pb-12">
                                <div className="flex justify-between items-end">
                                    <div className="space-y-1">
                                        <h2 className="text-2xl font-black text-white tracking-tighter uppercase italic">System Pulse</h2>
                                        <div className="flex items-center gap-2">
                                            <div className="w-1.5 h-1.5 rounded-full bg-blue-500 shadow-[0_0_8px_rgba(59,130,246,0.5)]" />
                                            <p className="text-gray-500 text-xs font-bold tracking-widest uppercase">Autonomous Monitoring Active</p>
                                        </div>
                                    </div>
                                    <div className="flex bg-[#11121d] border border-white/5 rounded-2xl p-3 px-6 gap-6 items-center shadow-2xl backdrop-blur-xl">
                                        <div className="flex flex-col">
                                            <span className="text-xs font-black text-gray-500 uppercase tracking-widest">Network Latency</span>
                                            <span className="text-sm font-mono text-green-400 font-bold">24ms</span>
                                        </div>
                                        <div className="w-px h-8 bg-white/5" />
                                        <div className="flex flex-col items-end">
                                            <span className="text-xs font-black text-gray-500 uppercase tracking-widest">Status Time</span>
                                            <span className="text-sm font-mono text-white">{new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}</span>
                                        </div>
                                    </div>
                                </div>

                                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
                                    {[
                                        { label: 'Completed Jobs', val: dashboardStats?.tasks?.completed || 0, icon: Activity, color: 'blue', border: 'border-blue-500/20' },
                                        { label: 'Datasets Found', val: dashboardStats?.projects_count || 0, icon: Database, color: 'green', border: 'border-green-500/20' },
                                        { label: 'CPU LOAD', val: `${dashboardStats?.system?.cpu}%`, icon: Cpu, color: 'purple', border: 'border-purple-500/20' },
                                        { label: 'Anomalies', val: anomaliesFound || 0, icon: AlertCircle, color: 'red', border: 'border-red-500/20' },
                                    ].map((s, i) => (
                                        <div key={i} className={`bg-[#11121d] p-5 rounded-2xl border ${s.border} bg-gradient-to-br from-white/[0.03] to-transparent space-y-4 hover:translate-y-[-2px] transition-all cursor-default shadow-xl group`}>
                                            <div className={`w-10 h-10 rounded-xl bg-${s.color}-500/10 flex items-center justify-center group-hover:scale-110 transition-transform`}>
                                                <s.icon className={`text-${s.color}-500 w-5 h-5`} />
                                            </div>
                                            <div>
                                                <div className="text-xs font-black text-gray-500 uppercase tracking-widest mb-1">{s.label}</div>
                                                <div className={`text-2xl font-black ${s.color === 'red' && s.val > 0 ? 'text-red-500 animate-pulse' : 'text-white'} tracking-tighter`}>{s.val}</div>
                                            </div>
                                        </div>
                                    ))}
                                </div>

                                <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
                                    <div className="lg:col-span-2 bg-[#11121d] rounded-2xl border border-white/5 p-6 min-h-[300px] flex flex-col shadow-2xl bg-gradient-to-br from-white/[0.02] to-transparent">
                                        <div className="flex items-center justify-between mb-6">
                                            <h3 className="text-xs font-black text-white uppercase tracking-widest flex items-center gap-2">
                                                <TrendingUp className="w-4 h-4 text-blue-500" />
                                                Temporal Density Matrix
                                            </h3>
                                            <button className="p-2 hover:bg-white/5 rounded-lg text-gray-500"><Maximize2 className="w-4 h-4" /></button>
                                        </div>
                                        <div className="flex-1 flex flex-col items-center justify-center opacity-40">
                                            <div className="relative mb-4">
                                                <div className="absolute inset-0 bg-blue-500/20 blur-3xl rounded-full" />
                                                <Activity className="w-16 h-16 text-gray-500 relative z-10" />
                                            </div>
                                            <p className="text-xs text-gray-600 font-black uppercase tracking-[0.2em]">Awaiting Data Stream</p>
                                        </div>
                                    </div>

                                    <div className="bg-[#11121d] border border-blue-500/20 rounded-2xl p-6 relative overflow-hidden group shadow-2xl bg-gradient-to-br from-blue-500/[0.05] to-transparent flex flex-col justify-between">
                                        <div className="absolute top-[-20px] right-[-20px] opacity-5 group-hover:scale-110 group-hover:rotate-12 transition-all duration-1000">
                                            <Globe className="w-48 h-48 text-blue-500" />
                                        </div>
                                        <div className="relative z-10 space-y-4">
                                            <div className="w-12 h-12 rounded-2xl bg-blue-500/10 flex items-center justify-center">
                                                <Globe className="w-6 h-6 text-blue-500" />
                                            </div>
                                            <h3 className="text-xl font-black text-white leading-tight tracking-tight uppercase">Global Network<br /><span className="text-blue-500">Insights</span></h3>
                                            <p className="text-gray-400 text-xs font-medium leading-relaxed">
                                                Integrated monitoring for 1,240km² of strategic infrastructure with millimetric precision.
                                            </p>
                                        </div>
                                        <button
                                            onClick={() => setActiveTab('analysis')}
                                            className="relative z-10 w-full bg-blue-600 text-white font-black py-3 rounded-xl text-xs uppercase tracking-[0.2em] hover:bg-blue-500 transition-all shadow-lg shadow-blue-600/20 active:scale-[0.98] mt-6"
                                        >
                                            Exploration Map
                                        </button>
                                    </div>
                                </div>
                            </div>
                        )}

                        {activeTab === 'queue' && (() => {
                            const filteredTasks = tasks.slice().reverse().filter(t =>
                                !taskSearch || t.id.toLowerCase().includes(taskSearch.toLowerCase()) || t.status.toLowerCase().includes(taskSearch.toLowerCase())
                            );
                            const totalPages = Math.max(1, Math.ceil(filteredTasks.length / pageSize));
                            const safePage = Math.min(currentPage, totalPages);
                            const pagedTasks = filteredTasks.slice((safePage - 1) * pageSize, safePage * pageSize);
                            return (
                            <div className="space-y-6 flex flex-col h-full animate-in fade-in duration-500">
                                <div className="flex flex-col md:flex-row justify-between items-end gap-6">
                                    <div className="space-y-1">
                                        <h2 className="text-2xl font-black text-white tracking-tighter uppercase italic">Work Queue</h2>
                                        <div className="flex items-center gap-2">
                                            <div className="w-1.5 h-1.5 rounded-full bg-blue-500 shadow-[0_0_8px_rgba(59,130,246,0.5)]" />
                                            <p className="text-gray-500 text-xs font-bold tracking-widest uppercase">System Load balancing: Optimal</p>
                                        </div>
                                    </div>
                                    <div className="flex flex-wrap gap-4 items-center bg-[#11121d] border border-white/5 p-2 px-4 rounded-2xl shadow-2xl backdrop-blur-xl">
                                        <div className="flex gap-2 items-center bg-white/5 p-1 rounded-xl border border-white/5">
                                            <CustomDatePicker value={filterStart} onChange={setFilterStart} placeholder="Start Date" />
                                            <span className="text-gray-700 mx-1">/</span>
                                            <CustomDatePicker value={filterEnd} onChange={setFilterEnd} placeholder="End Date" />
                                            {(filterStart || filterEnd) && (
                                                <button onClick={() => { setFilterStart(""); setFilterEnd(""); }} className="px-2 text-gray-500 hover:text-white transition-colors"><X size={14} /></button>
                                            )}
                                        </div>
                                        <div className="h-6 w-px bg-white/10 mx-2" />
                                        <div className="relative">
                                            <Filter className="absolute left-3 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-gray-600" />
                                            <input
                                                type="text"
                                                placeholder="Search task ID / status..."
                                                value={taskSearch}
                                                onChange={e => { setTaskSearch(e.target.value); setCurrentPage(1); }}
                                                className="bg-white/5 border border-white/10 rounded-xl pl-9 pr-3 py-2 text-xs text-white placeholder:text-gray-600 focus:border-blue-500/50 outline-none w-48"
                                            />
                                            {taskSearch && <button onClick={() => setTaskSearch("")} className="absolute right-2 top-1/2 -translate-y-1/2 text-gray-500 hover:text-white"><X size={12} /></button>}
                                        </div>
                                        <div className="h-6 w-px bg-white/10 mx-2" />
                                        <div className="flex gap-2">
                                            <button onClick={() => api.startQueue().then(refreshStatus)} className="p-2.5 rounded-xl bg-green-500/10 text-green-400 border border-green-500/20 font-black text-xs uppercase tracking-widest hover:bg-green-500/20 transition-all flex items-center gap-2">
                                                <Play className="w-3.5 h-3.5" /> Resume
                                            </button>
                                            <button onClick={() => api.stopQueue().then(refreshStatus)} className="p-2.5 rounded-xl bg-orange-500/10 text-orange-400 border border-orange-500/20 font-black text-xs uppercase tracking-widest hover:bg-orange-500/20 transition-all flex items-center gap-2">
                                                <XCircle className="w-3.5 h-3.5" /> Pause
                                            </button>
                                        </div>
                                    </div>
                                </div>

                                <div className="flex-1 bg-[#11121d] rounded-3xl border border-white/5 overflow-hidden flex flex-col">
                                    <div className="overflow-x-auto flex-1">
                                        <table className="w-full text-left">
                                            <thead>
                                                <tr className="bg-white/5 text-gray-500 text-xs font-black uppercase tracking-widest border-b border-white/5">
                                                    <th className="px-8 py-5">Status</th>
                                                    <th className="px-8 py-5">Identifier</th>
                                                    <th className="px-8 py-5">Timestamp</th>
                                                    <th className="px-8 py-5 text-right font-black">Utility</th>
                                                </tr>
                                            </thead>
                                            <tbody className="divide-y divide-white/[0.03] text-sm">
                                                {pagedTasks.length === 0 && (
                                                    <tr>
                                                        <td colSpan={4} className="px-8 py-32 text-center">
                                                            <div className="flex flex-col items-center opacity-20">
                                                                <ListTodo className="w-16 h-16 mb-4 text-gray-500" />
                                                                <p className="text-xs font-black uppercase tracking-[0.3em]">{taskSearch ? 'No matching tasks' : 'No Active Operations'}</p>
                                                            </div>
                                                        </td>
                                                    </tr>
                                                )}
                                                {pagedTasks.map(t => (
                                                    <tr key={t.id} className="hover:bg-white/5 group transition-colors" onContextMenu={(e) => { e.preventDefault(); setContextMenu({ x: e.clientX, y: e.clientY, taskId: t.id }); }}>
                                                        <td className="px-6 py-3">
                                                            <span className={`px-2 py-0.5 rounded-full text-xs font-black tracking-tighter border ${t.status === 'COMPLETED' ? 'bg-green-500/10 text-green-400 border-green-500/30' : t.status === 'RUNNING' ? 'bg-blue-500/10 text-blue-400 border-blue-500/30 animate-pulse' : t.status === 'FAILED' ? 'bg-red-500/10 text-red-400 border-red-500/30' : 'bg-gray-500/10 text-gray-500 border-white/10'}`}>
                                                                {t.status}
                                                            </span>
                                                        </td>
                                                        <td className="px-6 py-3 font-bold text-white uppercase tracking-tight text-xs">{t.id.split('-')[0]}</td>
                                                        <td className="px-6 py-3 text-gray-500 font-mono text-xs">{new Date(t.created_at).toLocaleString()}</td>
                                                        <td className="px-6 py-3 text-right">
                                                            <div className="flex justify-end gap-1.5">
                                                                <button onClick={() => runTaskNow(t.id)} className="p-1.5 hover:bg-white/10 rounded-lg text-green-400"><Play className="w-3.5 h-3.5" /></button>
                                                                <button onClick={() => showLogs(t.id)} className="p-1.5 hover:bg-white/10 rounded-lg text-blue-400"><Terminal className="w-3.5 h-3.5" /></button>
                                                            </div>
                                                        </td>
                                                    </tr>
                                                ))}
                                            </tbody>
                                        </table>
                                    </div>
                                    {/* Pagination bar */}
                                    <div className="flex items-center justify-between px-8 py-4 border-t border-white/5 bg-white/[0.01]">
                                        <div className="flex items-center gap-3">
                                            <span className="text-xs text-gray-500 font-bold">Rows per page:</span>
                                            {[10, 25, 50].map(n => (
                                                <button key={n} onClick={() => { setPageSize(n); setCurrentPage(1); }} className={`px-2 py-1 rounded-lg text-xs font-black transition-all ${pageSize === n ? 'bg-blue-600 text-white' : 'text-gray-500 hover:text-white hover:bg-white/10'}`}>{n}</button>
                                            ))}
                                        </div>
                                        <div className="flex items-center gap-2 text-xs text-gray-500">
                                            <span>{filteredTasks.length} total</span>
                                            <span className="text-gray-700">|</span>
                                            <button onClick={() => setCurrentPage(p => Math.max(1, p - 1))} disabled={safePage <= 1} className="p-1 rounded hover:bg-white/10 disabled:opacity-30 disabled:cursor-not-allowed"><ChevronLeft className="w-4 h-4" /></button>
                                            <span className="font-bold text-white">{safePage}</span>
                                            <span>/ {totalPages}</span>
                                            <button onClick={() => setCurrentPage(p => Math.min(totalPages, p + 1))} disabled={safePage >= totalPages} className="p-1 rounded hover:bg-white/10 disabled:opacity-30 disabled:cursor-not-allowed"><ChevronRight className="w-4 h-4" /></button>
                                        </div>
                                    </div>
                                </div>
                            </div>
                            );
                        })()}

                        {activeTab === 'builder' && (
                            <div className="h-full flex flex-col space-y-6 animate-in fade-in duration-500">
                                <div className="flex justify-between items-end">
                                    <div className="space-y-1">
                                        <h2 className="text-2xl font-black text-white tracking-tighter uppercase italic">Task Configuration</h2>
                                        <div className="flex items-center gap-2">
                                            <div className="w-1.5 h-1.5 rounded-full bg-blue-500 shadow-[0_0_8px_rgba(59,130,246,0.5)]" />
                                            <p className="text-gray-500 text-xs font-bold tracking-widest uppercase">Pipeline Architect v1.08</p>
                                        </div>
                                    </div>
                                    <div className="flex items-center gap-3">
                                        {/* Preset Dropdown */}
                                        <div className="relative" ref={presetMenuRef}>
                                            <button
                                                onClick={() => setShowPresetMenu(v => !v)}
                                                className="flex items-center gap-2 px-4 py-3 rounded-2xl bg-white/5 border border-white/10 text-gray-400 hover:text-white hover:bg-white/10 font-black text-xs uppercase tracking-widest transition-all"
                                            >
                                                <Settings className="w-4 h-4" /> Presets <ChevronRight className={`w-3 h-3 transition-transform ${showPresetMenu ? 'rotate-90' : ''}`} />
                                            </button>
                                            {showPresetMenu && (
                                                <div className="absolute right-0 top-full mt-2 w-56 bg-[#1a1b26] border border-white/10 rounded-xl shadow-2xl z-50 overflow-hidden">
                                                    <button
                                                        onClick={savePreset}
                                                        className="w-full flex items-center gap-3 px-4 py-3 text-xs font-black uppercase tracking-widest text-blue-400 hover:bg-blue-500/10 border-b border-white/5 transition-colors"
                                                    >
                                                        <Plus className="w-3.5 h-3.5" /> Save current as preset
                                                    </button>
                                                    {presets.length === 0 && (
                                                        <p className="px-4 py-4 text-xs text-gray-600 font-bold uppercase tracking-wider text-center">No presets saved</p>
                                                    )}
                                                    {presets.map(p => (
                                                        <div key={p.name} className="flex items-center justify-between px-4 py-2.5 hover:bg-white/5 group">
                                                            <button onClick={() => loadPreset(p)} className="flex-1 text-left text-xs text-gray-300 font-bold truncate hover:text-white">{p.name}</button>
                                                            <button onClick={() => deletePreset(p.name)} className="ml-2 text-gray-600 hover:text-red-400 opacity-0 group-hover:opacity-100 transition-all"><X className="w-3.5 h-3.5" /></button>
                                                        </div>
                                                    ))}
                                                </div>
                                            )}
                                        </div>
                                        <button onClick={pushTask} className="bg-blue-600 hover:bg-blue-500 text-white px-10 py-4 rounded-2xl flex items-center gap-4 font-black shadow-2xl shadow-blue-600/30 transition-all hover:translate-y-[-2px] active:translate-y-[1px] group">
                                            <Plus className="w-6 h-6 group-hover:rotate-90 transition-transform duration-300" />
                                            <span className="tracking-[0.2em] text-xs">CREATE OPERATION</span>
                                        </button>
                                    </div>
                                </div>

                                {/* Horizontal Tab Bar */}
                                <div className="flex gap-1 bg-[#11121d] border border-white/5 rounded-2xl p-1.5 overflow-x-auto scrollbar-hide">
                                    {/* Pipeline tab */}
                                    <button
                                        onClick={() => setBuilderTab('pipeline')}
                                        className={`flex items-center gap-2 px-4 py-2.5 rounded-xl whitespace-nowrap transition-all text-xs font-black uppercase tracking-widest flex-shrink-0 ${builderTab === 'pipeline' ? 'bg-blue-600 text-white shadow-lg shadow-blue-600/20' : 'text-gray-500 hover:text-white hover:bg-white/5'}`}
                                    >
                                        <Layers className="w-3.5 h-3.5" />
                                        Pipeline
                                        <span className={`px-1.5 py-0.5 rounded text-[10px] font-black ${builderTab === 'pipeline' ? 'bg-white/20' : 'bg-white/5'}`}>
                                            {PIPELINE_STRUCTURE[0].substeps?.filter(s => config.control?.[s.id]).length || 0}/{PIPELINE_STRUCTURE[0].substeps?.length}
                                        </span>
                                    </button>
                                    <div className="w-px bg-white/5 my-1 flex-shrink-0" />
                                    {/* Config group tabs */}
                                    {PARAMETER_GROUPS.map(g => {
                                        const filled = g.fields.filter((f: any) => {
                                            const v = config.in?.[f.key];
                                            return v !== undefined && v !== '' && v !== null;
                                        }).length;
                                        const isActive = builderTab === g.title;
                                        return (
                                            <button
                                                key={g.title}
                                                onClick={() => setBuilderTab(g.title)}
                                                className={`flex items-center gap-2 px-4 py-2.5 rounded-xl whitespace-nowrap transition-all text-xs font-black uppercase tracking-widest flex-shrink-0 ${isActive ? 'bg-blue-600 text-white shadow-lg shadow-blue-600/20' : 'text-gray-500 hover:text-white hover:bg-white/5'}`}
                                            >
                                                <g.icon className="w-3.5 h-3.5" />
                                                {g.title}
                                                {filled > 0 && (
                                                    <span className={`px-1.5 py-0.5 rounded text-[10px] font-black ${isActive ? 'bg-white/20' : 'bg-blue-500/20 text-blue-400'}`}>
                                                        {filled}
                                                    </span>
                                                )}
                                            </button>
                                        );
                                    })}
                                </div>

                                {/* Tab Content */}
                                <div className="flex-1 overflow-y-auto custom-scrollbar pb-6">
                                    {/* Pipeline Tab */}
                                    {builderTab === 'pipeline' && (
                                        <div className="bg-[#11121d] rounded-2xl border border-white/5 p-6 shadow-2xl animate-in fade-in duration-300">
                                            <div className="flex items-center justify-between mb-6">
                                                <div>
                                                    <h3 className="text-sm font-black text-white uppercase tracking-widest">Pipeline Flow</h3>
                                                    <p className="text-xs text-gray-500 mt-1">Select which processing steps to run</p>
                                                </div>
                                                <div className="flex gap-2">
                                                    <button onClick={() => PIPELINE_STRUCTURE[0].substeps?.forEach(s => { if (!config.control?.[s.id]) toggleStep(s.id); })} className="px-3 py-1.5 rounded-lg bg-blue-500/10 text-blue-400 text-xs font-black hover:bg-blue-500/20 transition-all">All On</button>
                                                    <button onClick={() => PIPELINE_STRUCTURE[0].substeps?.forEach(s => { if (config.control?.[s.id]) toggleStep(s.id); })} className="px-3 py-1.5 rounded-lg bg-white/5 text-gray-500 text-xs font-black hover:bg-white/10 hover:text-white transition-all">All Off</button>
                                                </div>
                                            </div>
                                            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                                                {PIPELINE_STRUCTURE[0].substeps?.map((s, idx) => (
                                                    <label key={s.id} className={`flex items-center gap-3 p-4 rounded-xl border-2 transition-all cursor-pointer ${config.control?.[s.id] ? 'bg-blue-600/10 border-blue-600/40 text-blue-100' : 'bg-white/[0.02] border-white/5 hover:border-white/15 text-gray-500 hover:text-gray-300'}`}>
                                                        <input type="checkbox" className="hidden" checked={!!config.control?.[s.id]} onChange={() => toggleStep(s.id)} />
                                                        <div className={`w-5 h-5 rounded-lg flex items-center justify-center border-2 flex-shrink-0 transition-all ${config.control?.[s.id] ? 'bg-blue-600 border-blue-600 shadow-lg shadow-blue-500/30' : 'border-gray-700 bg-black/20'}`}>
                                                            {config.control?.[s.id] && <CheckCircle2 className="w-3 h-3 text-white" />}
                                                        </div>
                                                        <div>
                                                            <div className="text-xs font-black uppercase tracking-wide">{s.label}</div>
                                                            <div className="text-[10px] text-gray-600 mt-0.5">Step {idx + 1}</div>
                                                        </div>
                                                    </label>
                                                ))}
                                            </div>
                                            {/* Top-level phases */}
                                            <div className="mt-6 pt-6 border-t border-white/5">
                                                <p className="text-xs text-gray-600 font-black uppercase tracking-widest mb-3">Additional Phases</p>
                                                <div className="flex gap-3">
                                                    {PIPELINE_STRUCTURE.slice(1).map(phase => (
                                                        <label key={phase.id} className={`flex items-center gap-3 px-4 py-3 rounded-xl border-2 cursor-pointer transition-all ${config.control?.[phase.id] ? 'bg-blue-600/10 border-blue-600/40 text-blue-100' : 'bg-white/[0.02] border-white/5 hover:border-white/15 text-gray-500 hover:text-gray-300'}`}>
                                                            <input type="checkbox" className="hidden" checked={!!config.control?.[phase.id]} onChange={() => toggleStep(phase.id)} />
                                                            <div className={`w-4 h-4 rounded flex items-center justify-center border-2 flex-shrink-0 transition-all ${config.control?.[phase.id] ? 'bg-blue-600 border-blue-600' : 'border-gray-700 bg-black/20'}`}>
                                                                {config.control?.[phase.id] && <CheckCircle2 className="w-2.5 h-2.5 text-white" />}
                                                            </div>
                                                            <phase.icon className="w-4 h-4" />
                                                            <div>
                                                                <div className="text-xs font-black uppercase tracking-wide">{phase.label}</div>
                                                                <div className="text-[10px] text-gray-600">{phase.desc}</div>
                                                            </div>
                                                        </label>
                                                    ))}
                                                </div>
                                            </div>
                                        </div>
                                    )}

                                    {/* Parameter Group Tabs */}
                                    {PARAMETER_GROUPS.map(g => builderTab === g.title && (
                                        <div key={g.title} className="bg-[#11121d] rounded-2xl border border-white/5 p-8 shadow-2xl animate-in fade-in duration-300">
                                            <div className="flex items-center gap-4 mb-8">
                                                <div className="w-10 h-10 bg-blue-500/10 rounded-2xl flex items-center justify-center border border-blue-500/20">
                                                    <g.icon className="w-5 h-5 text-blue-400" />
                                                </div>
                                                <div>
                                                    <h3 className="text-lg font-black text-white tracking-tight uppercase">{g.title}</h3>
                                                    <p className="text-xs text-gray-500 mt-0.5">{g.fields.length} parameters</p>
                                                </div>
                                            </div>
                                            <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-x-8 gap-y-8">
                                                {g.fields.map((f: any) => (
                                                    <div key={f.key} className="space-y-2.5 group/field">
                                                        <div className="flex items-center justify-between">
                                                            <label className="text-xs font-black uppercase tracking-[0.15em] text-gray-500 group-hover/field:text-blue-400 transition-colors">{f.label}</label>
                                                            <Tooltip text={f.desc} position="top">
                                                                <Info className="w-3.5 h-3.5 text-gray-700 hover:text-blue-500 transition-colors cursor-help" />
                                                            </Tooltip>
                                                        </div>
                                                        <div className="relative">
                                                            {f.type === 'date_range' ? (
                                                                <div className="flex gap-2">
                                                                    <CustomDatePicker placeholder="Start" value={config.in?.[f.key]?.[0] || ''} onChange={(v) => { const r = [...(config.in?.[f.key] || ["", ""])]; r[0] = v; updateInValue(f.key, r); }} />
                                                                    <CustomDatePicker placeholder="End" value={config.in?.[f.key]?.[1] || ''} onChange={(v) => { const r = [...(config.in?.[f.key] || ["", ""])]; r[1] = v; updateInValue(f.key, r); }} />
                                                                </div>
                                                            ) : f.type === 'select' ? (
                                                                <select className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-3 text-xs font-bold text-white focus:border-blue-500/50 outline-none appearance-none transition-all hover:bg-white/[0.08]" value={config.in?.[f.key] ?? ''} onChange={e => { const opt = f.options.find((o: any) => String(typeof o === 'object' ? o.value : o) === e.target.value); updateInValue(f.key, opt && typeof opt === 'object' ? opt.value : e.target.value); }}>
                                                                    {f.options.map((o: any) => <option key={typeof o === 'object' ? o.value : o} value={typeof o === 'object' ? o.value : o} className="bg-[#1a1b26]">{typeof o === 'object' ? o.label : o}</option>)}
                                                                </select>
                                                            ) : f.type === 'boolean' ? (
                                                                <div className="flex gap-2">
                                                                    <button onClick={() => updateInValue(f.key, f.mapTrue ?? true)} className={`flex-1 py-3 px-4 rounded-xl text-xs font-black border transition-all ${config.in?.[f.key] === (f.mapTrue ?? true) ? 'bg-blue-600 text-white border-blue-600 shadow-lg shadow-blue-600/20' : 'bg-white/5 text-gray-500 border-white/5 hover:bg-white/10 hover:text-gray-300'}`}>ON</button>
                                                                    <button onClick={() => updateInValue(f.key, f.mapFalse ?? false)} className={`flex-1 py-3 px-4 rounded-xl text-xs font-black border transition-all ${config.in?.[f.key] === (f.mapFalse ?? false) ? 'bg-red-600/20 text-red-500 border-red-600/30' : 'bg-white/5 text-gray-500 border-white/5 hover:bg-white/10 hover:text-gray-300'}`}>OFF</button>
                                                                </div>
                                                            ) : (
                                                                <input type={f.type === 'password' ? 'password' : 'text'} className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-3 text-xs font-mono text-blue-100 focus:border-blue-500/50 outline-none transition-all hover:bg-white/[0.08]" value={config.in?.[f.key] ?? ''} onChange={e => updateInValue(f.key, e.target.value)} placeholder={f.label} />
                                                            )}
                                                            {(f.type === 'select' || f.type === 'text' || f.type === 'number') && (
                                                                <div className="absolute right-3 top-1/2 -translate-y-1/2 pointer-events-none opacity-20">
                                                                    {f.type === 'select' ? <ChevronRight className="w-3 h-3 rotate-90" /> : <Terminal className="w-3 h-3" />}
                                                                </div>
                                                            )}
                                                        </div>
                                                    </div>
                                                ))}
                                            </div>
                                        </div>
                                    ))}
                                </div>
                            </div>
                        )}

                        {activeTab === 'analysis' && (
                            <div className="h-full flex flex-col space-y-3 overflow-hidden animate-in fade-in duration-500">
                                <div className="bg-[#11121d] border border-white/5 rounded-2xl px-5 py-3 flex justify-between items-center shadow-xl backdrop-blur-xl">
                                    <div className="flex items-center gap-3">
                                        <div className="w-8 h-8 rounded-xl bg-blue-500/10 flex items-center justify-center">
                                            <Globe className="text-blue-500 w-4 h-4" />
                                        </div>
                                        <div>
                                            <h2 className="text-sm font-black text-white uppercase tracking-tighter italic">Geospatial Analytics</h2>
                                            <div className="flex items-center gap-2">
                                                <div className="w-1 h-1 rounded-full bg-green-500 animate-pulse" />
                                                <span className="text-gray-600 text-xs font-bold tracking-widest uppercase">Live Vector Engine</span>
                                                {(mapPoints || []).length > 0 && (
                                                    <span className="px-2 py-0.5 bg-blue-500/10 text-blue-400 text-xs font-black rounded-md border border-blue-500/20 uppercase tracking-widest">
                                                        {mapPoints.length.toLocaleString()} Nodes
                                                    </span>
                                                )}
                                            </div>
                                        </div>
                                    </div>
                                    <Tooltip text="Refresh Data">
                                        <button onClick={async () => { await loadAnalysisFiles(); if (selectedFile) loadMapData(selectedFile); }} className={`p-2.5 bg-blue-600/10 border border-blue-500/20 rounded-xl transition-all ${loadingData ? 'text-blue-400' : 'text-blue-500 hover:bg-blue-600/20'}`}><RefreshCw className={`w-4 h-4 ${loadingData ? 'animate-spin' : ''}`} /></button>
                                    </Tooltip>
                                </div>

                                <div className="flex-1 min-h-0 relative bg-[#0d0e1a] rounded-[32px] border border-white/5 overflow-hidden shadow-[0_32px_96px_-12px_rgba(0,0,0,0.9)]">
                                    <MapLibrePanel
                                        points={mapVisible ? mapPoints : []}
                                        onPointClick={inspectPoint}
                                        basemap={basemap}
                                        vFilter={vFilter}
                                        is3D={is3D}
                                        profileMode={profileMode}
                                        profilePoints={profilePoints}
                                        onProfilePointAdd={(pt) => setProfilePoints(p => [...p, pt])}
                                        stacResults={stacResults}
                                        isSwipeMode={isSwipeMode}
                                        colorClasses={colorClasses}
                                    />

                                    {/* Dataset List Overlay */}
                                    {showDatasets && (
                                        <div className="absolute top-6 left-[68px] bottom-6 w-72 bg-[#0d0e1a]/90 backdrop-blur-3xl border border-white/10 rounded-[28px] flex flex-col overflow-hidden shadow-[0_32px_64px_-12px_rgba(0,0,0,0.8)] z-20 animate-in fade-in slide-in-from-left duration-300">
                                            <div className="p-5 border-b border-white/5 bg-white/[0.01]">
                                                <div className="flex items-center justify-between mb-4">
                                                    <div className="flex items-center gap-2.5">
                                                        <div className="w-2 h-2 rounded-full bg-blue-500 shadow-[0_0_12px_rgba(59,130,246,0.6)]" />
                                                        <h3 className="text-xs font-black tracking-[0.25em] text-white uppercase italic">Collections</h3>
                                                    </div>
                                                    <button onClick={() => setShowDatasets(false)} className="p-1.5 hover:bg-white/5 rounded-xl text-gray-600 transition-colors"><X className="w-3.5 h-3.5" /></button>
                                                </div>
                                                <div className="relative group">
                                                    <Filter className="absolute left-4 top-1/2 -translate-y-1/2 w-4 h-4 text-gray-600 group-focus-within:text-blue-500 transition-colors" />
                                                    <input
                                                        type="text"
                                                        placeholder="Quick search..."
                                                        value={searchQuery}
                                                        onChange={(e) => setSearchQuery(e.target.value)}
                                                        className="w-full bg-white/[0.03] border border-white/5 rounded-2xl py-3.5 pl-12 pr-4 text-[12px] text-white focus:border-blue-500/30 outline-none transition-all placeholder:text-gray-600"
                                                    />
                                                </div>
                                            </div>
                                            <div className="flex-1 overflow-y-auto p-4 space-y-3 custom-scrollbar">
                                                {(dataFiles || []).filter(f => f && f.name && (f.name.toLowerCase().includes(searchQuery.toLowerCase()) || (f.folder && f.folder.toLowerCase().includes(searchQuery.toLowerCase())))).map(f => (
                                                    <div
                                                        key={f.path}
                                                        className={`w-full group rounded-[20px] transition-all border p-1 ${selectedFile === f.path ? 'bg-blue-600/5 border-blue-500/30 shadow-lg' : 'bg-transparent border-transparent hover:bg-white/[0.02] hover:border-white/5'}`}
                                                    >
                                                        <div className="flex items-start gap-1">
                                                            <button
                                                                onClick={() => loadMapData(f.path)}
                                                                className="flex-1 text-left p-4 flex flex-col gap-2"
                                                            >
                                                                <div className={`text-[12px] font-black tracking-tight uppercase leading-[1.3] ${selectedFile === f.path ? 'text-white' : 'text-gray-400 group-hover:text-white'}`}>{f.name}</div>
                                                                <div className="flex items-center gap-2">
                                                                    <div className={`text-xs font-bold uppercase tracking-widest opacity-40 truncate ${selectedFile === f.path ? 'text-blue-300' : 'text-gray-600'}`}>{f.folder}</div>
                                                                </div>
                                                            </button>
                                                            {selectedFile === f.path && (
                                                                <button
                                                                    onClick={() => setMapVisible(!mapVisible)}
                                                                    className={`p-4 rounded-xl transition-all ${mapVisible ? 'text-blue-400 hover:text-blue-300' : 'text-gray-600 hover:text-gray-400'}`}
                                                                >
                                                                    <Globe className={`w-4 h-4 ${mapVisible ? 'opacity-100' : 'opacity-40 line-through'}`} />
                                                                </button>
                                                            )}
                                                        </div>
                                                    </div>
                                                ))}
                                            </div>
                                        </div>
                                    )}

                                    {/* Map Toolbar */}
                                    <div className="absolute top-6 left-6 z-30 flex flex-col gap-2">
                                        <div className="bg-[#0d0e1a]/85 backdrop-blur-2xl border border-white/10 rounded-2xl p-1.5 shadow-2xl flex flex-col gap-1">
                                            {/* Panels section */}
                                            <Tooltip text="Collections" position="right">
                                                <button onClick={() => setShowDatasets(!showDatasets)} className={`w-10 h-10 rounded-xl transition-all flex items-center justify-center ${showDatasets ? 'bg-blue-600 text-white shadow-lg shadow-blue-500/30' : 'text-gray-500 hover:text-white hover:bg-white/10'}`}>
                                                    <Database className="w-4 h-4" />
                                                </button>
                                            </Tooltip>
                                            <Tooltip text="Velocity Engine" position="right">
                                                <button onClick={() => setShowVelocityEngine(!showVelocityEngine)} className={`w-10 h-10 rounded-xl transition-all flex items-center justify-center ${showVelocityEngine ? 'bg-blue-600 text-white shadow-lg shadow-blue-500/30' : 'text-gray-500 hover:text-white hover:bg-white/10'}`}>
                                                    <Activity className="w-4 h-4" />
                                                </button>
                                            </Tooltip>
                                            <Tooltip text="STAC Discovery" position="right">
                                                <button onClick={() => setShowStacPanel(!showStacPanel)} className={`w-10 h-10 rounded-xl transition-all flex items-center justify-center ${showStacPanel ? 'bg-orange-500 text-white shadow-lg shadow-orange-500/30' : 'text-gray-500 hover:text-white hover:bg-white/10'}`}>
                                                    <Satellite className="w-4 h-4" />
                                                </button>
                                            </Tooltip>
                                            <div className="h-px bg-white/5 mx-1.5 my-0.5" />
                                            {/* Map tools section */}
                                            <Tooltip text={profileMode ? 'Exit Profile' : 'Profile'} position="right">
                                                <button onClick={() => { setProfileMode(!profileMode); setProfilePoints([]); }} className={`w-10 h-10 rounded-xl transition-all flex items-center justify-center ${profileMode ? 'bg-orange-500 text-white shadow-lg shadow-orange-500/30 animate-pulse' : 'text-gray-500 hover:text-white hover:bg-white/10'}`}>
                                                    <TrendingUp className="w-4 h-4" />
                                                </button>
                                            </Tooltip>
                                            <Tooltip text="Annotations" position="right">
                                                <button onClick={() => setShowAnnotations(!showAnnotations)} className={`w-10 h-10 rounded-xl transition-all flex items-center justify-center ${showAnnotations ? 'bg-purple-600 text-white shadow-lg' : 'text-gray-500 hover:text-white hover:bg-white/10'}`}>
                                                    <Command className="w-4 h-4" />
                                                </button>
                                            </Tooltip>
                                            <Tooltip text="3D Terrain" position="right">
                                                <button onClick={() => setIs3D(!is3D)} className={`w-10 h-10 rounded-xl transition-all flex items-center justify-center ${is3D ? 'bg-green-600 text-white shadow-lg' : 'text-gray-500 hover:text-white hover:bg-white/10'}`}>
                                                    <Box className="w-4 h-4" />
                                                </button>
                                            </Tooltip>
                                            <Tooltip text="Swipe Compare" position="right">
                                                <button onClick={() => setIsSwipeMode(!isSwipeMode)} className={`w-10 h-10 rounded-xl transition-all flex items-center justify-center ${isSwipeMode ? 'bg-purple-600 text-white shadow-lg' : 'text-gray-500 hover:text-white hover:bg-white/10'}`}>
                                                    <Maximize2 className="w-4 h-4" />
                                                </button>
                                            </Tooltip>
                                            <div className="h-px bg-white/5 mx-1.5 my-0.5" />
                                            {/* Basemap cycle */}
                                            <Tooltip text={`Basemap: ${basemap}`} position="right">
                                                <button onClick={() => setBasemap(basemap === 'dark' ? 'light' : basemap === 'light' ? 'satellite' : 'dark')} className="w-10 h-10 rounded-xl transition-all flex items-center justify-center text-gray-500 hover:text-white hover:bg-white/10">
                                                    {basemap === 'dark' ? <Moon className="w-4 h-4" /> : basemap === 'light' ? <Sun className="w-4 h-4" /> : <Globe className="w-4 h-4" />}
                                                </button>
                                            </Tooltip>
                                            <Tooltip text="Export GeoJSON" position="right">
                                                <button onClick={exportGeoJSON} disabled={!mapPoints || mapPoints.length === 0} className="w-10 h-10 rounded-xl transition-all flex items-center justify-center text-gray-500 hover:text-white hover:bg-white/10 disabled:opacity-30 disabled:cursor-not-allowed">
                                                    <Download className="w-4 h-4" />
                                                </button>
                                            </Tooltip>
                                        </div>
                                    </div>

                                    {/* STAC Discovery Panel */}
                                    {showStacPanel && (
                                        <div className="absolute top-6 right-6 bottom-6 w-80 bg-[#0d0e1a]/95 backdrop-blur-3xl border border-white/10 rounded-[32px] flex flex-col overflow-hidden shadow-[0_32px_96px_-12px_rgba(0,0,0,0.9)] z-30 animate-in fade-in slide-in-from-right duration-500">
                                            <div className="p-8 border-b border-white/5 bg-gradient-to-br from-orange-500/[0.05] to-transparent">
                                                <div className="flex items-center justify-between mb-8">
                                                    <div className="flex items-center gap-3">
                                                        <div className="w-2.5 h-2.5 rounded-full bg-orange-500 shadow-[0_0_15px_rgba(249,115,22,0.6)]" />
                                                        <h3 className="text-[13px] font-black tracking-[0.3em] text-white uppercase italic">STAC Engine</h3>
                                                    </div>
                                                    <button onClick={() => setShowStacPanel(false)} className="p-2 hover:bg-white/5 rounded-xl text-gray-500 transition-colors"><X className="w-4 h-4" /></button>
                                                </div>

                                                <div className="space-y-4">
                                                    <div className="space-y-2">
                                                        <label className="text-xs font-black text-gray-500 uppercase tracking-widest ml-1">Archive Source</label>
                                                        <select
                                                            value={stacQuery.collection}
                                                            onChange={(e) => setStacQuery({ ...stacQuery, collection: e.target.value })}
                                                            className="w-full bg-white/[0.03] border border-white/10 rounded-2xl px-4 py-3 text-xs font-bold text-white outline-none focus:border-orange-500/30 transition-all appearance-none"
                                                        >
                                                            <option value="sentinel-2-l2a" className="bg-[#1a1b26]">Sentinel-2 L2A (Optical)</option>
                                                            <option value="sentinel-1-grd" className="bg-[#1a1b26]">Sentinel-1 GRD (SAR)</option>
                                                            <option value="landsat-c2-l2" className="bg-[#1a1b26]">Landsat 8/9 C2 L2</option>
                                                        </select>
                                                    </div>

                                                    <button
                                                        onClick={handleStacSearch}
                                                        disabled={searchingStac}
                                                        className={`w-full py-4 rounded-2xl font-black text-xs uppercase tracking-[0.2em] transition-all flex items-center justify-center gap-3 ${searchingStac ? 'bg-white/5 text-gray-500 cursor-wait' : 'bg-orange-600 text-white shadow-lg shadow-orange-600/20 hover:bg-orange-500 hover:translate-y-[-2px]'}`}
                                                    >
                                                        {searchingStac ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Satellite className="w-4 h-4" />}
                                                        {searchingStac ? 'Querying Catalog...' : 'Initialize Discovery'}
                                                    </button>
                                                </div>
                                            </div>

                                            <div className="flex-1 overflow-y-auto p-6 space-y-4 custom-scrollbar bg-black/20">
                                                {(!stacResults || stacResults.length === 0) && !searchingStac && (
                                                    <div className="h-full flex flex-col items-center justify-center opacity-20 text-center px-10">
                                                        <Globe className="w-16 h-16 mb-4 text-gray-500" />
                                                        <p className="text-xs font-black uppercase tracking-[0.3em]">No items in current viewport</p>
                                                    </div>
                                                )}

                                                {(stacResults || []).map((item) => (
                                                    <div key={item.id} className="group bg-white/[0.02] border border-white/5 rounded-2xl overflow-hidden hover:border-orange-500/30 transition-all cursor-pointer">
                                                        <div className="aspect-video relative overflow-hidden">
                                                            <img
                                                                src={item.assets?.thumbnail?.href || item.assets?.rendered_preview?.href}
                                                                alt={item.id}
                                                                className="w-full h-full object-cover group-hover:scale-110 transition-transform duration-700 opacity-60 group-hover:opacity-100"
                                                            />
                                                            <div className="absolute inset-0 bg-gradient-to-t from-black/80 to-transparent" />
                                                            <div className="absolute bottom-3 left-3 flex flex-col gap-0.5">
                                                                <span className="text-xs font-black text-white truncate w-48">{item.id}</span>
                                                                <span className="text-xs font-bold text-orange-400 uppercase tracking-widest">{item.properties?.datetime ? new Date(item.properties.datetime).toLocaleDateString() : 'N/A'}</span>
                                                            </div>
                                                        </div>
                                                        <div className="p-4 flex items-center justify-between bg-white/[0.01]">
                                                            <div className="flex items-center gap-3">
                                                                <div className="flex flex-col">
                                                                    <span className="text-xs font-black text-gray-500 uppercase tracking-tighter">Cloud Cover</span>
                                                                    <span className="text-xs font-mono font-bold text-white">{(item.properties?.['eo:cloud_cover'] || 0).toFixed(1)}%</span>
                                                                </div>
                                                            </div>
                                                            <button className="px-5 py-2 bg-white/5 rounded-lg border border-white/5 text-xs font-black uppercase tracking-widest hover:bg-orange-600 hover:text-white transition-all">Task Item</button>
                                                        </div>
                                                    </div>
                                                ))}
                                            </div>
                                        </div>
                                    )}

                                    {/* Time-series Playback Controller */}
                                    {selectedFile && (
                                        <div className="absolute bottom-6 left-1/2 -translate-x-1/2 z-40 w-[560px] max-w-[70vw] animate-in slide-in-from-bottom duration-700">
                                            <div className="bg-[#0d0e1a]/90 backdrop-blur-3xl border border-white/10 rounded-[28px] p-6 shadow-[0_32px_64px_-12px_rgba(0,0,0,0.8)] flex flex-col gap-4">
                                                <div className="flex items-center justify-between">
                                                    <div className="flex items-center gap-3">
                                                        <button
                                                            onClick={() => setIsPlaying(!isPlaying)}
                                                            className={`w-10 h-10 rounded-xl flex items-center justify-center transition-all ${isPlaying ? 'bg-blue-600 text-white shadow-lg shadow-blue-500/40' : 'bg-white/5 text-gray-400 hover:bg-white/10'}`}
                                                        >
                                                            {isPlaying ? <Square className="w-4 h-4" /> : <Play className="w-4 h-4 ml-1" />}
                                                        </button>
                                                        <div className="flex flex-col">
                                                            <span className="text-xs font-black text-gray-500 uppercase tracking-widest">Temporal Analysis</span>
                                                            <span className="text-sm font-mono font-black text-blue-400">{playbackDate || 'Select Frame'}</span>
                                                        </div>
                                                    </div>
                                                    <div className="flex items-center gap-4">
                                                        <div className="flex items-center bg-white/5 px-3 py-1.5 rounded-xl border border-white/5 gap-2">
                                                            <span className="text-xs font-black text-gray-500 uppercase">1x</span>
                                                            <div className="w-40 h-1 bg-white/10 rounded-full overflow-hidden">
                                                                <div className="w-1/3 h-full bg-blue-500" />
                                                            </div>
                                                            <span className="text-xs font-black text-gray-500 uppercase">4x</span>
                                                        </div>
                                                        <button className="p-2.5 bg-white/5 rounded-xl border border-white/5 text-gray-400 hover:text-white transition-all"><Settings className="w-4 h-4" /></button>
                                                    </div>
                                                </div>

                                                <div className="relative h-2 bg-white/5 rounded-full group cursor-pointer">
                                                    <div className="absolute inset-0 flex items-center justify-between px-1">
                                                        {[...Array(12)].map((_, i) => (
                                                            <div key={i} className="w-1 h-1 rounded-full bg-white/10" />
                                                        ))}
                                                    </div>
                                                    <div className="absolute left-[30%] top-1/2 -translate-y-1/2 w-6 h-6 bg-white rounded-full shadow-2xl border-2 border-blue-600 flex items-center justify-center cursor-grab active:cursor-grabbing">
                                                        <div className="w-1 h-3 bg-blue-600/20 rounded-full" />
                                                    </div>
                                                </div>
                                            </div>
                                        </div>
                                    )}

                                    {/* Velocity Engine Panel */}
                                    {showVelocityEngine && !showStacPanel && (
                                    <div className="absolute top-6 right-6 z-20 w-72 bg-[#0d0e1a]/90 backdrop-blur-3xl border border-white/10 rounded-[28px] p-6 shadow-2xl animate-in fade-in duration-300 flex flex-col gap-5 max-h-[calc(100%-3rem)] overflow-y-auto scrollbar-hide">
                                        {/* Header */}
                                        <div className="flex items-center justify-between">
                                            <div className="flex items-center gap-2.5">
                                                <div className="w-2 h-2 rounded-full bg-blue-500 shadow-[0_0_12px_rgba(59,130,246,0.6)]" />
                                                <h4 className="text-xs font-black uppercase tracking-[0.2em] text-white">Velocity Engine</h4>
                                            </div>
                                            <div className="flex items-center gap-2 text-xs text-blue-400 font-mono font-bold">
                                                {mapPoints.length.toLocaleString()} <span className="text-gray-600 font-black">pts</span>
                                            </div>
                                        </div>

                                        {/* Range Filter */}
                                        <div className="space-y-3">
                                            <div className="flex items-center justify-between">
                                                <span className="text-xs font-black text-gray-500 uppercase tracking-widest">Filter Range</span>
                                                <span className="text-xs font-mono text-gray-400">{vFilter[0]} → {vFilter[1]} mm/y</span>
                                            </div>
                                            {/* Dual range track */}
                                            <div className="relative h-10 flex items-center">
                                                <div className="absolute left-0 right-0 h-2 bg-white/[0.06] rounded-full">
                                                    {(() => {
                                                        const bRange = vFilterBounds[1] - vFilterBounds[0] || 1;
                                                        const leftPct = ((vFilter[0] - vFilterBounds[0]) / bRange) * 100;
                                                        const rightPct = 100 - ((vFilter[1] - vFilterBounds[0]) / bRange) * 100;
                                                        return <div className="absolute h-full bg-gradient-to-r from-blue-600 to-blue-400 rounded-full shadow-[0_0_12px_rgba(59,130,246,0.4)]"
                                                            style={{ left: `${leftPct}%`, right: `${rightPct}%` }} />;
                                                    })()}
                                                </div>
                                                <input type="range" min={vFilterBounds[0]} max={vFilterBounds[1]} step="0.5"
                                                    value={vFilter[0]}
                                                    onChange={e => setVFilter([Math.min(Number(e.target.value), vFilter[1] - 0.5), vFilter[1]])}
                                                    className="dual-range"
                                                    style={{ zIndex: vFilter[0] >= vFilter[1] - 5 ? 3 : 2 }} />
                                                <input type="range" min={vFilterBounds[0]} max={vFilterBounds[1]} step="0.5"
                                                    value={vFilter[1]}
                                                    onChange={e => setVFilter([vFilter[0], Math.max(Number(e.target.value), vFilter[0] + 0.5)])}
                                                    className="dual-range"
                                                    style={{ zIndex: 2 }} />
                                            </div>
                                            <div className="flex justify-between">
                                                <input type="number" min={vFilterBounds[0]} max={vFilter[1]-0.5} step="0.5" value={vFilter[0]}
                                                    onChange={e => setVFilter([Math.min(Number(e.target.value), vFilter[1]-0.5), vFilter[1]])}
                                                    className="w-20 bg-white/[0.04] border border-white/10 rounded-xl px-3 py-1.5 text-xs font-mono text-white text-center focus:border-blue-500/50 outline-none" />
                                                <input type="number" min={vFilter[0]+0.5} max={vFilterBounds[1]} step="0.5" value={vFilter[1]}
                                                    onChange={e => setVFilter([vFilter[0], Math.max(Number(e.target.value), vFilter[0]+0.5)])}
                                                    className="w-20 bg-white/[0.04] border border-white/10 rounded-xl px-3 py-1.5 text-xs font-mono text-white text-center focus:border-blue-500/50 outline-none" />
                                            </div>
                                        </div>

                                        {/* Color Classes */}
                                        <div className="space-y-3 border-t border-white/5 pt-4">
                                            <div className="flex items-center justify-between">
                                                <span className="text-xs font-black text-gray-500 uppercase tracking-widest">Color Classes</span>
                                                <button onClick={() => setColorClasses([...DEFAULT_COLOR_CLASSES])}
                                                    className="text-xs text-gray-600 hover:text-gray-300 font-black uppercase tracking-wider transition-colors">↺ Reset</button>
                                            </div>
                                            <div className="space-y-1.5">
                                                {[...colorClasses].sort((a,b) => b.break - a.break).map((cls, i) => {
                                                    const sortedIdx = colorClasses.indexOf(cls);
                                                    return (
                                                    <div key={i} className="flex items-center gap-2 group">
                                                        {/* Color swatch — native color picker */}
                                                        <label className="relative cursor-pointer flex-shrink-0">
                                                            <div className="w-7 h-7 rounded-lg border-2 border-white/10 shadow-lg hover:scale-110 transition-transform"
                                                                style={{ backgroundColor: cls.color }} />
                                                            <input type="color" value={cls.color}
                                                                onChange={e => { const n = [...colorClasses]; n[sortedIdx] = {...cls, color: e.target.value}; setColorClasses(n); }}
                                                                className="absolute inset-0 opacity-0 cursor-pointer w-full h-full" />
                                                        </label>
                                                        {/* Break value */}
                                                        <div className="flex items-center gap-1 flex-1">
                                                            <span className="text-xs text-gray-600 font-mono">≥</span>
                                                            <input type="number" value={cls.break}
                                                                onChange={e => { const n = [...colorClasses]; n[sortedIdx] = {...cls, break: Number(e.target.value)}; setColorClasses(n); }}
                                                                className="w-full bg-white/[0.04] border border-white/[0.07] rounded-lg px-2 py-1 text-xs font-mono text-white text-center focus:border-blue-500/40 outline-none hover:bg-white/[0.07] transition-colors" />
                                                            <span className="text-xs text-gray-700 font-mono flex-shrink-0">mm/y</span>
                                                        </div>
                                                        {/* Delete */}
                                                        <button onClick={() => setColorClasses(colorClasses.filter((_, j) => j !== sortedIdx))}
                                                            className="opacity-0 group-hover:opacity-100 text-gray-600 hover:text-red-400 transition-all flex-shrink-0">
                                                            <X className="w-3.5 h-3.5" />
                                                        </button>
                                                    </div>
                                                    );
                                                })}
                                            </div>
                                            <button
                                                onClick={() => setColorClasses([...colorClasses, { break: 0, color: '#ffffff' }])}
                                                className="w-full flex items-center justify-center gap-2 py-2 rounded-xl border border-dashed border-white/10 text-xs text-gray-600 hover:text-white hover:border-white/30 transition-all font-black uppercase tracking-wider">
                                                <Plus className="w-3 h-3" /> Add Class
                                            </button>
                                        </div>
                                    </div>
                                    )}

                                    {/* Map Legend Panel */}
                                    <div className={`absolute bottom-6 z-20 w-40 bg-[#0d0e1a]/90 backdrop-blur-3xl border border-white/10 rounded-2xl p-4 shadow-2xl transition-all duration-300 ${showVelocityEngine && !showStacPanel ? 'right-[304px]' : 'right-6'}`}>
                                        <div className="text-xs font-black uppercase tracking-widest text-gray-500 mb-3">Legend (mm/y)</div>
                                        <div className="space-y-1.5">
                                            {[...colorClasses].sort((a,b) => b.break - a.break).map((cls, i) => (
                                                <div key={i} className="flex items-center gap-2.5">
                                                    <div className="w-2.5 h-2.5 rounded-sm flex-shrink-0 shadow" style={{ backgroundColor: cls.color }} />
                                                    <span className="text-xs font-mono text-white/70">{cls.break > 0 ? `+${cls.break}` : cls.break}</span>
                                                </div>
                                            ))}
                                        </div>
                                        <div className="mt-3 h-1 w-full rounded-full" style={{
                                            background: `linear-gradient(to right, ${[...colorClasses].sort((a,b)=>a.break-b.break).map(c=>c.color).join(',')})`
                                        }} />
                                    </div>
                                    {profileMode && profilePoints.length > 1 && (
                                        <div className="absolute bottom-6 left-6 right-6 z-30 h-48 bg-[#1a1b2a]/95 backdrop-blur-3xl border border-white/10 rounded-2xl p-6 shadow-2xl animate-in slide-in-from-bottom duration-500 overflow-hidden">
                                            <div className="absolute top-0 left-0 w-full h-[2px] bg-gradient-to-r from-transparent via-blue-500 to-transparent" />
                                            <div className="flex justify-between items-start mb-6">
                                                <div className="flex items-center gap-6">
                                                    <div>
                                                        <h4 className="text-xs font-black uppercase tracking-widest text-blue-400">Cross-section Profile</h4>
                                                        <p className="text-xs text-gray-500">{profileDate === 'VLOS' ? 'Velocity (mm/y)' : 'Displacement (mm)'} vs Distance</p>
                                                    </div>
                                                    <div className="flex bg-white/5 rounded-xl border border-white/5 p-1">
                                                        <select
                                                            className="bg-transparent text-xs font-black uppercase tracking-widest text-gray-300 outline-none px-2 py-1 cursor-pointer"
                                                            value={profileDate}
                                                            onChange={(e) => setProfileDate(e.target.value)}
                                                        >
                                                            <option value="VLOS" className="bg-[#1a1b2a]">Mean Velocity</option>
                                                            {Object.keys(profilePoints[0] || {})
                                                                .filter(k => k.startsWith('D') && k.length === 9 && !isNaN(parseInt(k.substring(1))))
                                                                .sort()
                                                                .map(k => (
                                                                    <option key={k} value={k} className="bg-[#1a1b2a]">
                                                                        {k.substring(1, 5)}-{k.substring(5, 7)}-{k.substring(7, 9)}
                                                                    </option>
                                                                ))
                                                            }
                                                        </select>
                                                    </div>
                                                </div>
                                                <button onClick={() => setProfilePoints([])} className="text-gray-500 hover:text-white"><X size={14} /></button>
                                            </div>
                                            <div className="h-24">
                                                <ResponsiveContainer width="100%" height="100%">
                                                    <LineChart data={(() => {
                                                        let totalDist = 0;
                                                        const getDist = (p1: any, p2: any) => {
                                                            const R = 6371e3;
                                                            const dLat = (p2.LAT - p1.LAT) * Math.PI / 180;
                                                            const dLon = (p2.LON - p1.LON) * Math.PI / 180;
                                                            const a = Math.sin(dLat / 2) * Math.sin(dLat / 2) +
                                                                Math.cos(p1.LAT * Math.PI / 180) * Math.cos(p2.LAT * Math.PI / 180) *
                                                                Math.sin(dLon / 2) * Math.sin(dLon / 2);
                                                            return R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
                                                        };
                                                        return profilePoints.map((p, i) => {
                                                            if (i > 0) totalDist += getDist(profilePoints[i - 1], p);
                                                            return {
                                                                dist: Math.round(totalDist),
                                                                val: parseFloat(p[profileDate] ?? p[profileDate.toLowerCase()] ?? 0)
                                                            };
                                                        });
                                                    })()}>
                                                        <XAxis dataKey="dist" stroke="#94a3b8" fontSize={9} label={{ value: 'Distance (m)', position: 'insideBottom', offset: -5, fill: '#64748b', fontSize: 8 }} />
                                                        <YAxis stroke="#94a3b8" fontSize={9} />
                                                        <Line type="monotone" dataKey="val" stroke="#f97316" strokeWidth={3} dot={{ r: 4, fill: '#f97316' }} />
                                                        <CartesianGrid stroke="#ffffff05" vertical={false} />
                                                        <ChartTooltip
                                                            contentStyle={{ backgroundColor: '#1a1b26', border: 'none', borderRadius: '12px', fontSize: '10px' }}
                                                            formatter={(val: any) => [val.toFixed(2) + (profileDate === 'VLOS' ? ' mm/y' : ' mm'), 'Value']}
                                                            labelFormatter={(label) => `Distance: ${label} m`}
                                                        />
                                                    </LineChart>
                                                </ResponsiveContainer>
                                            </div>
                                        </div>
                                    )}

                                    {loadingData && (
                                        <div className="absolute inset-0 z-50 bg-[#0d0e1a]/40 backdrop-blur-md flex items-center justify-center">
                                            <div className="flex flex-col items-center gap-4">
                                                <div className="w-16 h-16 rounded-3xl bg-blue-500/10 flex items-center justify-center border border-blue-500/20">
                                                    <RefreshCw className="w-8 h-8 text-blue-500 animate-spin" />
                                                </div>
                                                <div className="text-center">
                                                    <span className="text-xs font-black tracking-[0.3em] text-white uppercase block">Streaming Nodes</span>
                                                    <span className="text-xs font-bold text-gray-500 uppercase mt-1 block tracking-widest">Synchronizing Map Vector Engine</span>
                                                </div>
                                            </div>
                                        </div>
                                    )}
                                </div>
                            </div>
                        )}
                    </div>
                </div>
            </main>

            {/* Overlays */}
            {selectedPoint && (
                <div className="fixed inset-0 z-[1000] bg-[#0b0c14]/80 backdrop-blur-xl flex items-center justify-center p-8 animate-in fade-in duration-300">
                    <div className="w-full max-w-5xl bg-[#11121d] border border-white/10 rounded-[40px] shadow-[0_0_100px_rgba(0,0,0,0.5)] overflow-hidden flex flex-col animate-in zoom-in-95 duration-300">
                        <div className="px-10 py-8 border-b border-white/5 flex justify-between items-center bg-white/2">
                            <div>
                                <h3 className="text-3xl font-black text-white tracking-tight">Kinematic Analysis</h3>
                                <div className="flex items-center gap-4 mt-1">
                                    <p className="text-blue-500 font-mono text-xs uppercase font-bold">
                                        ID: {selectedPoint.CODE}
                                    </p>
                                    <button
                                        onClick={() => {
                                            if (comparisonPoints.some(p => p.CODE === selectedPoint.CODE)) {
                                                setComparisonPoints(comparisonPoints.filter(p => p.CODE !== selectedPoint.CODE));
                                            } else {
                                                setComparisonPoints([...comparisonPoints, { ...selectedPoint, tsData }]);
                                            }
                                        }}
                                        className={`px-3 py-1 rounded-full text-xs font-black transition-all ${comparisonPoints.some(p => p.CODE === selectedPoint.CODE) ? 'bg-red-500 text-white' : 'bg-blue-600 text-white'}`}
                                    >
                                        {comparisonPoints.some(p => p.CODE === selectedPoint.CODE) ? '- REMOVE FROM COMPARISON' : '+ ADD TO COMPARISON'}
                                    </button>
                                </div>
                            </div>
                            <div className="flex gap-4">
                                {comparisonPoints.length > 0 && (
                                    <button onClick={() => setCompareMode(!compareMode)} className={`px-6 py-2 rounded-xl border text-xs font-black transition-all ${compareMode ? 'bg-purple-600 border-purple-600' : 'border-white/10 hover:bg-white/5'}`}>
                                        COMPARE {comparisonPoints.length} POINTS
                                    </button>
                                )}
                                <button onClick={() => { setSelectedPoint(null); setCompareMode(false); }} className="p-4 bg-white/5 rounded-2xl hover:bg-red-500/20 hover:text-red-500 transition-all"><XCircle className="w-8 h-8" /></button>
                            </div>
                        </div>
                        <div className="p-10 flex-col space-y-10">
                            {!compareMode ? (
                                <>
                                    <div className="grid grid-cols-4 gap-8">
                                        {[
                                            { l: 'Mean Velocity', v: `${(selectedPoint?.vlos ?? selectedPoint?.VLOS ?? 0).toFixed(2)} mm / yr`, c: (selectedPoint?.vlos ?? selectedPoint?.VLOS ?? 0) < 0 ? 'text-red-400' : 'text-green-400' },
                                            { l: 'Latitude', v: (selectedPoint?.lat ?? selectedPoint?.LAT ?? 0).toFixed(6) },
                                            { l: 'Longitude', v: (selectedPoint?.lon ?? selectedPoint?.LON ?? 0).toFixed(6) },
                                            { l: 'Epochs', v: selectedPoint?.total_epochs ?? tsData.length },
                                        ].map((s, i) => (
                                            <div key={i} className="bg-white/2 border border-white/5 rounded-3xl p-6">
                                                <div className="text-gray-500 text-xs font-black uppercase tracking-widest mb-1">{s.l}</div>
                                                <div className={`text-xl font-black tracking-tighter ${s.c || 'text-white'}`}>{s.v}</div>
                                            </div>
                                        ))}
                                    </div>
                                    <div className="h-96 w-full bg-black/40 rounded-[32px] p-10 border border-white/5">
                                        {loadingTs ? (
                                            <div className="h-full flex items-center justify-center"><RefreshCw className="w-10 h-10 text-blue-500 animate-spin" /></div>
                                        ) : (
                                            <ResponsiveContainer width="100%" height="100%">
                                                <LineChart data={tsData}>
                                                    <CartesianGrid strokeDasharray="3 3" stroke="#ffffff08" vertical={false} />
                                                    <XAxis
                                                        dataKey="date"
                                                        stroke="#94a3b8"
                                                        fontSize={10}
                                                        axisLine={false}
                                                        tickLine={false}
                                                        tickFormatter={v => v.length >= 8 ? `${v.slice(6, 8)}/${v.slice(4, 6)}/${v.slice(0, 4)}` : v}
                                                    />
                                                    <YAxis stroke="#94a3b8" fontSize={10} axisLine={false} tickLine={false} />
                                                    <ChartTooltip contentStyle={{ backgroundColor: '#1a1b26', border: 'none', borderRadius: '16px', boxShadow: '0 20px 50px rgba(0,0,0,0.5)', color: '#fff' }} />
                                                    <ReferenceLine y={0} stroke="#ffffff20" />
                                                    <Line type="monotone" dataKey="value" stroke="#3b82f6" strokeWidth={3} dot={{ r: 3, fill: '#3b82f6', strokeWidth: 0 }} activeDot={{ r: 6, strokeWidth: 0 }} />
                                                </LineChart>
                                            </ResponsiveContainer>
                                        )}
                                    </div>
                                </>
                            ) : (
                                <div className="space-y-10">
                                    <div className="flex gap-4 overflow-x-auto pb-4 scrollbar-hide">
                                        {comparisonPoints.map(p => (
                                            <div key={p.CODE} className="flex-shrink-0 bg-white/5 border border-white/10 rounded-2xl px-6 py-3 flex items-center gap-4">
                                                <div className="w-2 h-2 rounded-full bg-blue-500" />
                                                <span className="text-xs font-black text-white">{p.CODE}</span>
                                                <span className={`text-xs font-bold ${(p.vlos ?? p.VLOS ?? 0) < 0 ? 'text-red-400' : 'text-green-400'}`}>{(p.vlos ?? p.VLOS ?? 0).toFixed(2)}</span>
                                                <button onClick={() => setComparisonPoints(comparisonPoints.filter(cp => cp.CODE !== p.CODE))} className="text-gray-500 hover:text-red-500">
                                                    <X size={12} />
                                                </button>
                                            </div>
                                        ))}
                                    </div>
                                    <div className="h-[500px] w-full bg-black/40 rounded-[32px] p-10 border border-white/5">
                                        <ResponsiveContainer width="100%" height="100%">
                                            <LineChart>
                                                <CartesianGrid strokeDasharray="3 3" stroke="#ffffff08" vertical={false} />
                                                <XAxis
                                                    dataKey="date"
                                                    allowDuplicatedCategory={false}
                                                    stroke="#94a3b8"
                                                    fontSize={10}
                                                    axisLine={false}
                                                    tickLine={false}
                                                />
                                                <YAxis stroke="#94a3b8" fontSize={10} axisLine={false} tickLine={false} />
                                                <ChartTooltip contentStyle={{ backgroundColor: '#1a1b26', border: 'none', borderRadius: '16px', color: '#fff' }} />
                                                <Legend wrapperStyle={{ paddingTop: '20px' }} />
                                                {comparisonPoints.map((p, i) => (
                                                    <Line
                                                        key={p.CODE}
                                                        type="monotone"
                                                        data={p.tsData}
                                                        dataKey="value"
                                                        name={p.CODE}
                                                        stroke={[`#3b82f6`, `#ef4444`, `#10b981`, `#f59e0b`, `#8b5cf6`][i % 5]}
                                                        strokeWidth={3}
                                                        dot={{ r: 2 }}
                                                    />
                                                ))}
                                            </LineChart>
                                        </ResponsiveContainer>
                                    </div>
                                </div>
                            )}
                        </div>
                    </div>
                </div>
            )}

            {viewTaskLogs && (
                <div className="fixed inset-0 z-[1000] bg-[#0b0c14]/80 backdrop-blur-xl flex items-center justify-center p-8 animate-in fade-in">
                    <div className="w-full max-w-4xl h-[70vh] bg-[#11121d] rounded-[32px] border border-white/10 flex flex-col shadow-2xl overflow-hidden">
                        <div className="p-8 border-b border-white/5 flex justify-between items-center bg-white/2">
                            <h3 className="font-black uppercase tracking-widest text-xs text-blue-500">System Terminal Buffer</h3>
                            <button onClick={() => setViewTaskLogs(null)} className="px-6 py-2 bg-white/5 rounded-xl text-xs font-bold hover:bg-white/10">STAIR DOWN</button>
                        </div>
                        <div className="flex-1 overflow-auto p-10 font-mono text-xs bg-[#08090f] leading-relaxed">
                            {taskLogContent.length === 0 && <div className="text-gray-700 italic">No output in buffer yet...</div>}
                            {taskLogContent.map((l, i) => <div key={i} className="text-gray-400 border-l-2 border-transparent hover:border-blue-500/50 hover:bg-white/2 px-4 py-0.5">{l}</div>)}
                            <div ref={taskLogsEndRef} />
                        </div>
                    </div>
                </div>
            )}

            {contextMenu.taskId && (
                <div className="fixed z-[2000] w-56 bg-[#1a1b2a] border border-white/10 rounded-2xl shadow-2xl py-2 overflow-hidden backdrop-blur-xl animate-in fade-in zoom-in-95" style={{ top: contextMenu.y, left: contextMenu.x }}>
                    <button onClick={() => { runTaskNow(contextMenu.taskId!); setContextMenu({ x: 0, y: 0, taskId: null }); }} className="w-full text-left px-5 py-3 text-xs font-bold text-green-400 hover:bg-white/5 flex items-center gap-3"><Play className="w-4 h-4" /> RE-RUN BLOCK</button>
                    <button onClick={() => { stopTask(contextMenu.taskId!); setContextMenu({ x: 0, y: 0, taskId: null }); }} className="w-full text-left px-5 py-3 text-xs font-bold text-yellow-400 hover:bg-white/5 flex items-center gap-3"><Square className="w-4 h-4" /> ABORT TASK</button>
                    <div className="h-px bg-white/5 my-1" />
                    <button onClick={() => { removeTask(contextMenu.taskId!); setContextMenu({ x: 0, y: 0, taskId: null }); }} className="w-full text-left px-5 py-3 text-xs font-bold text-red-500 hover:bg-white/5 flex items-center gap-3"><Trash2 className="w-4 h-4" /> PURGE FROM QUEUE</button>
                </div>
            )}
        </div>
    );
}

// --- Map Component ---
function buildColorExpr(classes: {break: number, color: string}[]): any[] {
    const sorted = [...classes].sort((a, b) => a.break - b.break);
    if (sorted.length === 0) return ['literal', '#abd9e9'];
    const expr: any[] = ['step', ['number', ['get', 'VLOS'], 0], sorted[0].color];
    sorted.forEach(c => expr.push(c.break, c.color));
    return expr;
}

function MapLibrePanel({ points, onPointClick, basemap, vFilter, is3D, profileMode, profilePoints, onProfilePointAdd, stacResults, isSwipeMode, colorClasses }: {
    points: any[], onPointClick: (pt: any) => void, basemap: 'dark' | 'light' | 'satellite',
    vFilter: [number, number], is3D: boolean, profileMode?: boolean, profilePoints?: any[], onProfilePointAdd?: (pt: any) => void,
    stacResults?: any[], isSwipeMode?: boolean, colorClasses?: {break: number, color: string}[]
}) {
    const mapContainer = useRef<HTMLDivElement>(null);
    const map = useRef<maplibregl.Map | null>(null);
    const pointsRef = useRef(points);
    const onPointClickRef = useRef(onPointClick);
    const vFilterRef = useRef(vFilter);
    const is3DRef = useRef(is3D);
    const profileModeRef = useRef(profileMode);
    const onProfilePointAddRef = useRef(onProfilePointAdd);
    const stacResultsRef = useRef(stacResults);
    const colorClassesRef = useRef(colorClasses);

    const isSwipeModeRef = useRef(isSwipeMode);

    useEffect(() => { pointsRef.current = points; }, [points]);
    useEffect(() => { onPointClickRef.current = onPointClick; }, [onPointClick]);
    useEffect(() => { vFilterRef.current = vFilter; }, [vFilter]);
    useEffect(() => { is3DRef.current = is3D; }, [is3D]);
    useEffect(() => { profileModeRef.current = profileMode; }, [profileMode]);
    useEffect(() => { onProfilePointAddRef.current = onProfilePointAdd; }, [onProfilePointAdd]);
    useEffect(() => { stacResultsRef.current = stacResults; }, [stacResults]);
    useEffect(() => { isSwipeModeRef.current = isSwipeMode; }, [isSwipeMode]);
    useEffect(() => { colorClassesRef.current = colorClasses; }, [colorClasses]);

    // Update circle-color paint when colorClasses changes
    useEffect(() => {
        const m = map.current;
        if (!m || !colorClasses || colorClasses.length === 0) return;
        const update = () => {
            try {
                if (m.isStyleLoaded() && m.getLayer('points-layer')) {
                    m.setPaintProperty('points-layer', 'circle-color', buildColorExpr(colorClasses));
                }
            } catch (e) { console.warn('Color update failed', e); }
        };
        if (m.isStyleLoaded()) update();
        else m.once('styledata', update);
    }, [colorClasses]);

    const getStyle = (b: string) => {
        if (b === 'dark') return 'https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json';
        if (b === 'light') return 'https://basemaps.cartocdn.com/gl/positron-gl-style/style.json';
        return {
            "version": 8,
            "sources": {
                "esri-satellite": {
                    "type": "raster",
                    "tiles": ["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"],
                    "tileSize": 256
                },
                "osm-labels": {
                    "type": "raster",
                    "tiles": ["https://basemaps.cartocdn.com/light_only_labels/{z}/{x}/{y}.png"],
                    "tileSize": 256
                }
            },
            "layers": [
                { "id": "satellite", "type": "raster", "source": "esri-satellite" },
                { "id": "labels", "type": "raster", "source": "osm-labels" }
            ]
        } as any;
    };

    useEffect(() => {
        if (!mapContainer.current) return;

        const m = new maplibregl.Map({
            container: mapContainer.current,
            style: getStyle(basemap),
            center: [106.6297, 10.8231],
            zoom: 12,
            pitch: is3D ? 60 : 0,
            bearing: is3D ? -20 : 0,
            attributionControl: false,
            fadeDuration: 0
        });

        map.current = m;

        const setupLayers = () => {
            if (!m.getSource('points')) {
                const currentPoints = pointsRef.current;
                m.addSource('points', {
                    type: 'geojson',
                    data: {
                        type: 'FeatureCollection',
                        features: currentPoints.map(pt => ({
                            type: 'Feature',
                            geometry: { type: 'Point', coordinates: [parseFloat(pt.LON), parseFloat(pt.LAT)] },
                            properties: pt
                        }))
                    }
                });

                m.addLayer({
                    id: 'points-layer',
                    type: 'circle',
                    source: 'points',
                    paint: {
                        'circle-radius': ['interpolate', ['linear'], ['zoom'], 10, 2, 16, 8],
                        'circle-color': buildColorExpr(colorClassesRef.current ?? DEFAULT_COLOR_CLASSES),
                        'circle-stroke-width': 0,
                        'circle-stroke-color': 'transparent',
                        'circle-opacity': 0.8
                    }
                });

                // Apply initial filters
                if (vFilterRef.current) {
                    const vExpr: any = ['number', ['get', 'VLOS'], 0];
                    m.setFilter('points-layer', [
                        'all',
                        ['>=', vExpr, vFilterRef.current[0]],
                        ['<=', vExpr, vFilterRef.current[1]]
                    ] as any);
                }

                m.on('click', 'points-layer', (e: any) => {
                    if (e.features?.[0]) {
                        const props = e.features[0].properties;
                        // Find the full data point from original points to get all time columns
                        const originalPoint = pointsRef.current.find(p => p.CODE === props.CODE);
                        if (!originalPoint) return;

                        const processedProps = {
                            ...originalPoint,
                            VLOS: parseFloat(originalPoint.VLOS ?? originalPoint.vlos ?? 0),
                            LAT: parseFloat(originalPoint.LAT ?? originalPoint.lat ?? 0),
                            LON: parseFloat(originalPoint.LON ?? originalPoint.lon ?? 0)
                        };

                        if (profileModeRef.current) {
                            onProfilePointAddRef.current?.(processedProps);
                        } else {
                            onPointClickRef.current(processedProps);
                        }
                    }
                });
                m.on('mouseenter', 'points-layer', () => { m.getCanvas().style.cursor = 'pointer'; });
                m.on('mouseleave', 'points-layer', () => { m.getCanvas().style.cursor = ''; });

                if (currentPoints.length > 0) {
                    const bounds = new maplibregl.LngLatBounds();
                    let hasValid = false;
                    currentPoints.forEach(pt => {
                        const lon = parseFloat(pt.LON);
                        const lat = parseFloat(pt.LAT);
                        if (!isNaN(lon) && !isNaN(lat)) { bounds.extend([lon, lat]); hasValid = true; }
                    });
                    if (hasValid) {
                        m.fitBounds(bounds, { padding: 80, animate: false });
                    }
                }

                // Profile Layers
                m.addSource('profile-line', {
                    type: 'geojson',
                    data: { type: 'FeatureCollection', features: [] }
                });
                m.addLayer({
                    id: 'profile-line-layer',
                    type: 'line',
                    source: 'profile-line',
                    paint: { 'line-color': '#f97316', 'line-width': 3, 'line-dasharray': [2, 1] }
                });
                m.addLayer({
                    id: 'profile-points-layer',
                    type: 'circle',
                    source: 'profile-line',
                    paint: { 'circle-radius': 6, 'circle-color': '#f97316', 'circle-stroke-width': 2, 'circle-stroke-color': '#fff' }
                });

                // STAC Footprints Source
                m.addSource('stac-footprints', {
                    type: 'geojson',
                    data: { type: 'FeatureCollection', features: [] }
                });
                m.addLayer({
                    id: 'stac-footprints-layer',
                    type: 'fill',
                    source: 'stac-footprints',
                    paint: { 'fill-color': '#f97316', 'fill-opacity': 0.1, 'fill-outline-color': '#f97316' }
                });
            }
        };

        m.on('load', setupLayers);
        // 'style.load' fires on initial load AND after every setStyle() call — use it to restore layers
        m.on('style.load', () => {
            if (!m.getSource('points')) setupLayers();
        });

        return () => {
            m.remove();
            map.current = null;
        };
    }, []); // Empty dependency array to run only once

    useEffect(() => {
        const m = map.current;
        if (!m) return;
        m.setPitch(is3D ? 60 : 0);
        m.setBearing(is3D ? -20 : 0);

        const updateTerrain = () => {
            if (!m.isStyleLoaded()) return;
            try {
                if (is3D) {
                    if (!m.getSource('terrain')) {
                        m.addSource('terrain', {
                            type: 'raster-dem',
                            url: 'https://demotiles.maplibre.org/terrain-tiles/tilejson.json',
                            tileSize: 256
                        });
                        m.setTerrain({ source: 'terrain', exaggeration: 1.5 });
                    }
                } else {
                    if (m.getTerrain()) m.setTerrain(null as any);
                }
            } catch (e) { console.warn("Terrain update failed", e); }
        };

        if (m.isStyleLoaded()) updateTerrain();
        else m.once('styledata', updateTerrain);

    }, [is3D]);

    useEffect(() => {
        const m = map.current;
        if (!m) return;

        const updateFilter = () => {
            if (!m.isStyleLoaded()) return;
            const vExpr: any = ['number', ['get', 'VLOS'], 0];
            try {
                if (m.getLayer('points-layer')) {
                    m.setFilter('points-layer', [
                        'all',
                        ['>=', vExpr, vFilter[0]],
                        ['<=', vExpr, vFilter[1]]
                    ] as any);
                }
            } catch (e) { console.warn("Filter update failed", e); }
        };

        if (m.isStyleLoaded()) updateFilter();
        else m.once('styledata', updateFilter);
    }, [vFilter]);

    useEffect(() => {
        if (!mapContainer.current) return;
        const m = map.current;
        if (m) {
            try {
                m.setStyle(getStyle(basemap));
            } catch (e) { console.warn("Style update failed", e); }
        }
    }, [basemap]);

    useEffect(() => {
        const m = map.current;
        if (!m || !m.isStyleLoaded()) return;
        const source = m.getSource('stac-footprints') as maplibregl.GeoJSONSource;
        if (source) {
            source.setData({
                type: 'FeatureCollection',
                features: (stacResults || []).filter(f => f && f.geometry).map(f => ({
                    type: 'Feature',
                    geometry: f.geometry,
                    properties: f.properties
                }))
            });
        }
    }, [stacResults]);

    useEffect(() => {
        const m = map.current;
        if (!m || !m.isStyleLoaded()) return;

        const source = m.getSource('profile-line') as maplibregl.GeoJSONSource;
        if (source) {
            const pts = (profilePoints || []).map(p => {
                const ln = parseFloat(p.LON);
                const lt = parseFloat(p.LAT);
                return (!isNaN(ln) && !isNaN(lt)) ? [ln, lt] : null;
            }).filter(p => p !== null) as [number, number][];
            const features: any[] = [];
            if (pts.length > 0) {
                features.push({
                    type: 'Feature',
                    geometry: { type: 'LineString', coordinates: pts }
                });
                pts.forEach(p => {
                    features.push({
                        type: 'Feature',
                        geometry: { type: 'Point', coordinates: p }
                    });
                });
            }
            source.setData({ type: 'FeatureCollection', features });
        }
    }, [profilePoints]);

    useEffect(() => {
        const m = map.current;
        if (!m || !m.isStyleLoaded()) return;

        const source = m.getSource('points') as maplibregl.GeoJSONSource;
        if (source) {
            source.setData({
                type: 'FeatureCollection',
                features: (points || []).map(pt => {
                    const ln = parseFloat(pt.LON);
                    const lt = parseFloat(pt.LAT);
                    if (isNaN(ln) || isNaN(lt)) return null;
                    return {
                        type: 'Feature',
                        geometry: { type: 'Point', coordinates: [ln, lt] },
                        properties: {
                            ...pt,
                            VLOS: parseFloat(pt.VLOS ?? pt.vlos ?? 0)
                        }
                    };
                }).filter(f => f !== null) as any[]
            });

            if (points.length > 0) {
                const bounds = new maplibregl.LngLatBounds();
                let hasValid = false;
                points.forEach(pt => {
                    const lon = parseFloat(pt.LON);
                    const lat = parseFloat(pt.LAT);
                    if (!isNaN(lon) && !isNaN(lat)) { bounds.extend([lon, lat]); hasValid = true; }
                });
                if (hasValid) m.fitBounds(bounds, { padding: 100, duration: 2000 });
            }
        }
    }, [points]);


    // Swipe Mode Logic
    useEffect(() => {
        if (isSwipeMode) {
            // Need a reload to setup swipe
            // But for now, let's just assume we handle it via return
        }
    }, [isSwipeMode]);

    // If swipe mode is active, we need a different render structure
    // However, to keep it simple within one component, we can use a ref for the second container
    // and initialize a second map only when needed.

    // Actually, properly implementing swipe requires two maps from the start or a complete re-init.
    // Let's rely on re-mounting by Key or similar if we want to switch modes entirely, 
    // OR we can try to hack it.
    // BETTER APPROACH: Return a split container if isSwipeMode is true.

    // But `map.current` is single.

    // Let's implement a ref for the comparison map
    const compareMap = useRef<maplibregl.Map | null>(null);
    const compareContainer = useRef<HTMLDivElement>(null);
    const compareRef = useRef<any>(null); // The Compare instance

    useEffect(() => {
        // Toggle swipe mode
        if (isSwipeMode && map.current && mapContainer.current) {

            // Wait for render cycle to ensure compareContainer is available
            setTimeout(() => {
                if (!compareContainer.current || compareMap.current) return;

                const m2 = new maplibregl.Map({
                    container: compareContainer.current,
                    style: getStyle('satellite'), // Default to satellite for comparison
                    center: map.current!.getCenter(),
                    zoom: map.current!.getZoom(),
                    pitch: map.current!.getPitch(),
                    bearing: map.current!.getBearing(),
                    attributionControl: false
                });

                compareMap.current = m2;

                m2.on('load', () => {
                    if (map.current && compareMap.current && !compareRef.current && mapContainer.current) {
                        // @ts-ignore
                        compareRef.current = new Compare(map.current, compareMap.current, mapContainer.current.parentElement, {
                            mousemove: true,
                            orientation: 'vertical'
                        });
                    }
                });
            }, 100);

        } else {
            // Cleanup if swipe mode exists
            if (!isSwipeMode) {
                if (compareRef.current) { compareRef.current.remove(); compareRef.current = null; }
                if (compareMap.current) { compareMap.current.remove(); compareMap.current = null; }
            }
        }

    }, [isSwipeMode]);

    return (
        <div className="relative w-full h-full">
            <div ref={mapContainer} className={`absolute inset-0 w-full h-full ${isSwipeMode ? 'z-10' : 'z-20'}`} />
            {isSwipeMode && <div ref={compareContainer} className="absolute inset-0 w-full h-full z-10" />}
        </div>
    );
}

export default App;
