import { useState, useEffect, useRef } from 'react';
import {
    Activity, Settings, Terminal, Play, Square, RefreshCw,
    AlertCircle, Layers, Database, Globe, Cpu, ChevronRight, ChevronLeft, CheckCircle2,
    Command, List, Plus, Calendar, Trash2, XCircle, Info, Filter, X, Box,
    TrendingUp
} from 'lucide-react';
import maplibregl from 'maplibre-gl';
import 'maplibre-gl/dist/maplibre-gl.css';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip as ChartTooltip, ResponsiveContainer, ReferenceLine } from 'recharts';
import * as api from './api';

// --- Parameter Grouping Definition ---
const PARAMETER_GROUPS = [
    {
        title: "Global Settings",
        icon: Globe,
        fields: [
            { key: "PROJECT_NAME", label: "Project Name", desc: "Unique identifier for the processing project.", type: "text" },
            {
                key: "ENGINE", label: "Engine", desc: "Processing engine to use (e.g., PYTHON, MATLAB).",
                type: "select", options: ["PYTHON", "MATLAB"]
            },
            {
                key: "STAMPS", label: "Processing Mode", desc: "StaMPS processing mode (e.g., NORMAL, SMALL).",
                type: "select", options: ["NORMAL", "PSDS"]
            },
            {
                key: "OOBJ", label: "Processing Object", desc: "Processing object type.",
                type: "select", options: ["normal", "earthquake", "volcanoes", "bridges", "landslides"]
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
                type: "select", options: ["SNAPHU", "IRLS"]
            },
            { key: "unwrap_grid_size", label: "Step 6: Unwrap Grid Size", desc: "Grid size for unwrapping.", type: "number" },
            { key: "unwrap_time_win", label: "Step 6: Unwrap Time Window", desc: "Time window for smoothing in unwrapping.", type: "number" },
            {
                key: "scla_deramp", label: "Step 7: SCLA Deramp", desc: "Deramping in Spatially Correlated Look Angle error.",
                type: "boolean", mapTrue: "y", mapFalse: "n"
            },
            { key: "max_topo_err", label: "Step 7: Max Topo Error", desc: "Maximum allowed topographic error.", type: "number" },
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
                    className="w-full bg-black/20 border border-white/10 rounded-lg pl-10 pr-3 py-2 text-gray-200 focus:outline-none focus:border-primary/50 font-mono text-sm uppercase"
                    placeholder={placeholder}
                    value={value || ''}
                    onChange={(e) => onChange(e.target.value)}
                    onFocus={() => setIsOpen(true)}
                />
                <Calendar className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-gray-500" />
            </div>
            {isOpen && (
                <div className="absolute top-full left-0 mt-2 w-64 bg-[#1a1b26] border border-white/10 rounded-xl shadow-2xl z-[100] p-4">
                    <div className="flex items-center justify-between mb-4">
                        <button onClick={handlePrevMonth} className="p-1 hover:bg-white/10 rounded-lg text-gray-400"><ChevronLeft className="w-4 h-4" /></button>
                        <span className="font-bold text-gray-200 text-sm">{viewDate.toLocaleString('default', { month: 'long', year: 'numeric' })}</span>
                        <button onClick={handleNextMonth} className="p-1 hover:bg-white/10 rounded-lg text-gray-400"><ChevronRight className="w-4 h-4" /></button>
                    </div>
                    <div className="grid grid-cols-7 gap-1">
                        {days.map((day, i) => (
                            <button
                                key={i}
                                disabled={!day}
                                onClick={() => day && handleSelectDate(day)}
                                className={`h-7 w-7 rounded text-xs ${!day ? 'invisible' : (value && parseInt(value.substring(6, 8)) === day ? 'bg-primary text-white' : 'text-gray-300 hover:bg-white/10')}`}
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

// --- Main App Component ---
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

    // Data Analysis State
    const [dataFiles, setDataFiles] = useState<any[]>([]);
    const [selectedFile, setSelectedFile] = useState<string | null>(null);
    const selectedFileRef = useRef<string | null>(null);
    const [mapPoints, setMapPoints] = useState<any[]>([]);
    const [loadingData, setLoadingData] = useState(false);
    const [selectedPoint, setSelectedPoint] = useState<any>(null);
    const [tsData, setTsData] = useState<any[]>([]);
    const [loadingTs, setLoadingTs] = useState(false);
    const [basemap, setBasemap] = useState<'dark' | 'light' | 'satellite'>('dark');
    const [vFilter, setVFilter] = useState<[number, number]>([-50, 50]);
    const [is3D, setIs3D] = useState(false);
    const [compareMode, setCompareMode] = useState(false);
    const [comparisonPoints, setComparisonPoints] = useState<any[]>([]);
    const [dashboardStats, setDashboardStats] = useState<any>(null);
    const [anomaliesFound, setAnomaliesFound] = useState(0);
    const [profileMode, setProfileMode] = useState(false);
    const [profilePoints, setProfilePoints] = useState<any[]>([]);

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
        const intv = setInterval(() => {
            refreshStatus();
            refreshQueue();
            if (activeTab === 'dashboard') loadDashboard();
        }, 3000);
        return () => clearInterval(intv);
    }, [activeTab, filterStart, filterEnd]);

    // --- Actions ---
    const pushTask = async () => {
        try {
            const ctrl = { ...config.control };
            const substeps = PIPELINE_STRUCTURE[0].substeps;
            if (substeps && substeps.some((s: any) => ctrl[s.id])) ctrl['mamanger_run'] = true;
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
    const loadAnalysisFiles = async () => { try { const res = await api.getDataFiles(); setDataFiles(res.data.files); } catch (e) { console.error(e); } };
    const loadMapData = async (path: string) => {
        setSelectedFile(path);
        selectedFileRef.current = path;
        setLoadingData(true);
        setSelectedPoint(null);
        try {
            const res = await api.loadData(path);
            setMapPoints(res.data.points);
            setAnomaliesFound(res.data.anomalies_found || 0);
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

    return (
        <div className="flex h-screen bg-[#0b0c14] text-gray-100 overflow-hidden font-sans">
            {/* Sidebar */}
            <aside className="w-20 lg:w-64 bg-[#11121d] border-r border-white/5 flex flex-col items-center py-8 z-30">
                <div className="flex items-center gap-3 mb-10">
                    <div className="w-10 h-10 rounded-2xl bg-blue-600 flex items-center justify-center shadow-lg shadow-blue-500/20">
                        <Activity className="text-white w-6 h-6" />
                    </div>
                    <span className="text-xl font-black tracking-tighter hidden lg:block">VINSAR</span>
                </div>

                <nav className="w-full px-4 space-y-2">
                    {[
                        { id: 'dashboard', icon: Activity, label: 'Dashboard' },
                        { id: 'queue', icon: List, label: 'Task Queue' },
                        { id: 'builder', icon: Plus, label: 'Task Builder' },
                        { id: 'analysis', icon: Database, label: 'Analysis' },
                    ].map(t => (
                        <button
                            key={t.id}
                            onClick={() => setActiveTab(t.id)}
                            className={`w-full flex items-center justify-center lg:justify-start gap-4 px-4 py-3 rounded-xl transition-all ${activeTab === t.id ? 'bg-blue-600 text-white shadow-xl shadow-blue-500/10' : 'text-gray-500 hover:text-white hover:bg-white/5'}`}
                        >
                            <t.icon className="w-5 h-5" />
                            <span className="font-bold text-sm hidden lg:block">{t.label}</span>
                        </button>
                    ))}
                </nav>

                <div className="mt-auto w-full px-4 text-center">
                    <div className="p-4 rounded-2xl bg-white/5 border border-white/5 hidden lg:block">
                        <div className="flex items-center gap-2 mb-1 justify-center">
                            <span className={`w-2 h-2 rounded-full ${queueStatus ? 'bg-green-500 animate-pulse' : 'bg-gray-500'}`} />
                            <span className="text-[10px] uppercase font-bold text-gray-400">Queue {queueStatus ? 'Active' : 'Idle'}</span>
                        </div>
                        <div className="text-xs font-mono text-gray-500">{status}</div>
                    </div>
                </div>
            </aside>

            {/* Content Area */}
            <main className="flex-1 flex flex-col relative overflow-hidden">
                <div className="flex-1 p-8 overflow-y-auto scrollbar-hide relative z-10">
                    <div className="max-w-7xl mx-auto h-full flex flex-col">
                        {error && (
                            <div className="mb-6 bg-red-500/10 border border-red-500/20 text-red-400 p-4 rounded-2xl flex items-center justify-between">
                                <div className="flex items-center gap-3"><AlertCircle className="w-5 h-5" /> {error}</div>
                                <button onClick={() => setError(null)} className="text-xs font-bold uppercase hover:underline">Dismiss</button>
                            </div>
                        )}

                        {activeTab === 'dashboard' && (
                            <div className="space-y-12 animate-in fade-in duration-700 pb-20">
                                <div className="flex justify-between items-end">
                                    <div>
                                        <h2 className="text-6xl font-black text-white tracking-tighter">System Pulse</h2>
                                        <p className="text-gray-500 mt-2 font-medium">Real-time telemetries and project health</p>
                                    </div>
                                    <div className="flex gap-4">
                                        <div className="flex flex-col items-end">
                                            <span className="text-[10px] font-black text-blue-500 uppercase tracking-widest mb-1">Last Update</span>
                                            <span className="text-sm font-mono text-gray-400">{new Date().toLocaleTimeString()}</span>
                                        </div>
                                    </div>
                                </div>

                                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-8">
                                    <div className="bg-[#11121d] p-8 rounded-[40px] border border-white/5 space-y-6 hover:border-blue-500/30 transition-all cursor-default group">
                                        <div className="w-14 h-14 rounded-2xl bg-blue-500/10 flex items-center justify-center group-hover:scale-110 transition-transform"><Activity className="text-blue-500 w-7 h-7" /></div>
                                        <div>
                                            <div className="text-[10px] font-black text-gray-500 uppercase tracking-widest mb-1">Completed Jobs</div>
                                            <div className="text-5xl font-black text-white">{dashboardStats?.tasks?.completed || 0}</div>
                                        </div>
                                    </div>
                                    <div className="bg-[#11121d] p-8 rounded-[40px] border border-white/5 space-y-6 hover:border-green-500/30 transition-all cursor-default group">
                                        <div className="w-14 h-14 rounded-2xl bg-green-500/10 flex items-center justify-center group-hover:scale-110 transition-transform"><Database className="text-green-500 w-7 h-7" /></div>
                                        <div>
                                            <div className="text-[10px] font-black text-gray-500 uppercase tracking-widest mb-1">Datasets Found</div>
                                            <div className="text-5xl font-black text-white">{dashboardStats?.projects_count || 0}</div>
                                        </div>
                                    </div>
                                    <div className="bg-[#11121d] p-8 rounded-[40px] border border-white/5 space-y-6 hover:border-purple-500/30 transition-all cursor-default group">
                                        <div className="w-14 h-14 rounded-2xl bg-purple-500/10 flex items-center justify-center group-hover:scale-110 transition-transform"><Cpu className="text-purple-500 w-7 h-7" /></div>
                                        <div>
                                            <div className="text-[10px] font-black text-gray-500 uppercase tracking-widest mb-1">CPU UTILIZATION</div>
                                            <div className="text-5xl font-black text-white">{dashboardStats?.system?.cpu}%</div>
                                        </div>
                                    </div>
                                    <div className="bg-[#11121d] p-8 rounded-[40px] border border-white/5 space-y-6 hover:border-red-500/30 transition-all cursor-default group">
                                        <div className="w-14 h-14 rounded-2xl bg-red-500/10 flex items-center justify-center group-hover:scale-110 transition-transform"><AlertCircle className="text-red-500 w-7 h-7" /></div>
                                        <div>
                                            <div className="text-[10px] font-black text-gray-500 uppercase tracking-widest mb-1">Anomalies Detected</div>
                                            <div className="text-5xl font-black text-red-500">{anomaliesFound || 0}</div>
                                        </div>
                                    </div>
                                </div>

                                <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
                                    <div className="lg:col-span-2 bg-[#11121d] rounded-[48px] border border-white/5 p-12 relative overflow-hidden">
                                        <h3 className="text-2xl font-black mb-10">Temporal Processing Density</h3>
                                        <div className="h-64 flex items-end gap-3">
                                            {tasks.length > 0 ? tasks.slice(-20).map((t, i) => (
                                                <div key={i} className="flex-1 bg-gradient-to-t from-blue-600 to-blue-400/50 rounded-lg transition-all hover:brightness-125" style={{ height: `${(new Date(t.created_at).getHours() / 24) * 100}%` }} title={t.id} />
                                            )) : <div className="w-full flex items-center justify-center text-gray-600 italic">No tasks recorded in current session</div>}
                                        </div>
                                        <div className="absolute top-0 right-0 p-12 opacity-5"><Activity size={160} /></div>
                                    </div>

                                    <div className="bg-gradient-to-br from-blue-600 via-blue-700 to-indigo-800 rounded-[48px] p-12 flex flex-col justify-between shadow-2xl shadow-blue-600/30 relative group overflow-hidden">
                                        <div className="absolute inset-0 bg-white/5 opacity-0 group-hover:opacity-100 transition-opacity" />
                                        <Globe className="w-16 h-16 text-white/20 mb-10" />
                                        <div className="z-10">
                                            <h4 className="text-3xl font-black text-white leading-tight">Global InSAR Network Insight</h4>
                                            <p className="text-blue-100/60 text-sm mt-4 font-medium leading-relaxed">
                                                Active monitoring of millimetric surface deformations across 1,240km² of infrastructure projects.
                                            </p>
                                        </div>
                                        <button onClick={() => setActiveTab('analysis')} className="w-full bg-white text-blue-700 py-5 rounded-[24px] font-black text-xs uppercase tracking-widest mt-12 hover:scale-[1.02] active:scale-[0.98] transition-all z-10">
                                            Exploration Map
                                        </button>
                                    </div>
                                </div>
                            </div>
                        )}

                        {activeTab === 'queue' && (
                            <div className="space-y-8 flex flex-col h-full">
                                <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-4">
                                    <div>
                                        <h2 className="text-4xl font-black text-white">Work Queue</h2>
                                        <p className="text-gray-500 text-sm">Monitor system processes and task lifecycle</p>
                                    </div>
                                    <div className="flex flex-wrap gap-4 items-center">
                                        <div className="flex gap-2 items-center bg-white/5 p-1 rounded-xl border border-white/5">
                                            <CustomDatePicker value={filterStart} onChange={setFilterStart} placeholder="Start Date" />
                                            <span className="text-gray-600">→</span>
                                            <CustomDatePicker value={filterEnd} onChange={setFilterEnd} placeholder="End Date" />
                                            {(filterStart || filterEnd) && (
                                                <button onClick={() => { setFilterStart(""); setFilterEnd(""); }} className="px-2 text-gray-500 hover:text-white"><X size={14} /></button>
                                            )}
                                        </div>
                                        <div className="h-8 w-px bg-white/10 hidden md:block" />
                                        <div className="flex gap-4">
                                            <button onClick={() => api.startQueue().then(refreshStatus)} className="px-6 py-2.5 rounded-xl bg-green-500/10 text-green-400 border border-green-500/20 font-bold text-xs uppercase tracking-widest">Resume</button>
                                            <button onClick={() => api.stopQueue().then(refreshStatus)} className="px-6 py-2.5 rounded-xl bg-red-500/10 text-red-400 border border-red-500/20 font-bold text-xs uppercase tracking-widest">Pause</button>
                                        </div>
                                    </div>
                                </div>

                                <div className="flex-1 bg-[#11121d] rounded-3xl border border-white/5 overflow-hidden flex flex-col">
                                    <div className="overflow-x-auto">
                                        <table className="w-full text-left">
                                            <thead>
                                                <tr className="bg-white/5 text-gray-500 text-[10px] font-black uppercase tracking-widest border-b border-white/5">
                                                    <th className="px-8 py-5">Status</th>
                                                    <th className="px-8 py-5">Identifier</th>
                                                    <th className="px-8 py-5">Timestamp</th>
                                                    <th className="px-8 py-5 text-right">Utility</th>
                                                </tr>
                                            </thead>
                                            <tbody className="divide-y divide-white/5 text-sm">
                                                {tasks.length === 0 && <tr><td colSpan={4} className="px-8 py-20 text-center text-gray-600 italic">No tasks active. Use builder to initialize a run.</td></tr>}
                                                {tasks.slice().reverse().map(t => (
                                                    <tr key={t.id} className="hover:bg-white/5 group transition-colors" onContextMenu={(e) => { e.preventDefault(); setContextMenu({ x: e.clientX, y: e.clientY, taskId: t.id }); }}>
                                                        <td className="px-8 py-6">
                                                            <span className={`px-3 py-1 rounded-full text-[10px] font-black tracking-tighter border ${t.status === 'COMPLETED' ? 'bg-green-500/10 text-green-400 border-green-500/30' : t.status === 'RUNNING' ? 'bg-blue-500/10 text-blue-400 border-blue-500/30 animate-pulse' : 'bg-gray-500/10 text-gray-500 border-white/10'}`}>
                                                                {t.status}
                                                            </span>
                                                        </td>
                                                        <td className="px-8 py-6 font-bold text-white uppercase tracking-tight">{t.id.split('-')[0]}</td>
                                                        <td className="px-8 py-6 text-gray-500 font-mono text-xs">{new Date(t.created_at).toLocaleString()}</td>
                                                        <td className="px-8 py-6 text-right">
                                                            <div className="flex justify-end gap-2">
                                                                <button onClick={() => runTaskNow(t.id)} className="p-2 hover:bg-white/10 rounded-lg text-green-400"><Play className="w-4 h-4" /></button>
                                                                <button onClick={() => showLogs(t.id)} className="p-2 hover:bg-white/10 rounded-lg text-blue-400"><Terminal className="w-4 h-4" /></button>
                                                            </div>
                                                        </td>
                                                    </tr>
                                                ))}
                                            </tbody>
                                        </table>
                                    </div>
                                </div>
                            </div>
                        )}

                        {activeTab === 'builder' && (
                            <div className="h-full flex flex-col space-y-8">
                                <div className="flex justify-between items-center">
                                    <div>
                                        <h2 className="text-4xl font-black text-white">Task Builder</h2>
                                        <p className="text-gray-500 text-sm">Configure processing parameters and pipeline modules</p>
                                    </div>
                                    <button onClick={pushTask} className="bg-blue-600 hover:bg-blue-500 text-white px-8 py-4 rounded-2xl flex items-center gap-3 font-black shadow-2xl shadow-blue-600/20">
                                        <Plus className="w-5 h-5" /> INITIALIZE RUN
                                    </button>
                                </div>

                                <div className="flex-1 overflow-auto grid grid-cols-1 xl:grid-cols-3 gap-8 pb-10">
                                    <div className="xl:col-span-1 space-y-8">
                                        <div className="bg-[#11121d] rounded-3xl border border-white/5 p-8">
                                            <h3 className="text-lg font-black mb-6 uppercase tracking-widest text-blue-400 flex items-center gap-2">Modules <Info className="w-4 h-4 opacity-30" /></h3>
                                            <div className="space-y-4">
                                                {PIPELINE_STRUCTURE[0].substeps?.map(s => (
                                                    <label key={s.id} className={`flex items-center gap-4 p-4 rounded-2xl border transition-all cursor-pointer ${config.control?.[s.id] ? 'bg-blue-600/10 border-blue-600/30 text-blue-100' : 'bg-white/5 border-white/5 hover:bg-white/10 text-gray-500'}`}>
                                                        <input type="checkbox" className="hidden" checked={!!config.control?.[s.id]} onChange={() => toggleStep(s.id)} />
                                                        <div className={`w-5 h-5 rounded-lg flex items-center justify-center border ${config.control?.[s.id] ? 'bg-blue-600 border-blue-600' : 'border-gray-700'}`}>
                                                            {config.control?.[s.id] && <CheckCircle2 className="w-3 h-3 text-white" />}
                                                        </div>
                                                        <span className="text-xs font-black uppercase tracking-tight">{s.label}</span>
                                                    </label>
                                                ))}
                                            </div>
                                        </div>
                                    </div>

                                    <div className="xl:col-span-2 space-y-8">
                                        {PARAMETER_GROUPS.map(g => (
                                            <div key={g.title} className="bg-[#11121d] rounded-3xl border border-white/5 p-8">
                                                <div className="flex items-center gap-3 mb-8">
                                                    <div className="p-3 bg-white/5 rounded-2xl"><g.icon className="w-5 h-5 text-gray-400" /></div>
                                                    <h3 className="text-xl font-black">{g.title}</h3>
                                                </div>
                                                <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
                                                    {g.fields.map((f: any) => (
                                                        <div key={f.key} className="space-y-2">
                                                            <div className="flex items-center gap-2">
                                                                <label className="text-[10px] font-black uppercase tracking-widest text-gray-500">{f.label}</label>
                                                                <div className="group relative">
                                                                    <AlertCircle className="w-3 h-3 text-gray-700 cursor-help" />
                                                                    <div className="absolute bottom-full left-0 mb-2 w-48 p-3 bg-gray-900 text-[10px] rounded-xl opacity-0 group-hover:opacity-100 transition-opacity pointer-events-none border border-white/5 z-50">
                                                                        {f.desc}
                                                                    </div>
                                                                </div>
                                                            </div>
                                                            {f.type === 'date_range' ? (
                                                                <div className="flex gap-2">
                                                                    <CustomDatePicker placeholder="Start" value={config.in?.[f.key]?.[0] || ''} onChange={(v) => { const r = [...(config.in?.[f.key] || ["", ""])]; r[0] = v; updateInValue(f.key, r); }} />
                                                                    <CustomDatePicker placeholder="End" value={config.in?.[f.key]?.[1] || ''} onChange={(v) => { const r = [...(config.in?.[f.key] || ["", ""])]; r[1] = v; updateInValue(f.key, r); }} />
                                                                </div>
                                                            ) : f.type === 'select' ? (
                                                                <select className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-3 text-sm focus:border-blue-500/50 outline-none appearance-none" value={config.in?.[f.key] || ''} onChange={e => updateInValue(f.key, e.target.value)}>
                                                                    {f.options.map((o: any) => <option key={typeof o === 'string' ? o : o.value} value={typeof o === 'string' ? o : o.value} className="bg-[#1a1b26]">{typeof o === 'string' ? o : o.label}</option>)}
                                                                </select>
                                                            ) : f.type === 'boolean' ? (
                                                                <div className="flex gap-2">
                                                                    <button onClick={() => updateInValue(f.key, f.mapTrue ?? true)} className={`flex-1 py-1 px-4 rounded-lg text-[10px] font-black border transition-all ${config.in?.[f.key] === (f.mapTrue ?? true) ? 'bg-blue-600 text-white border-blue-600' : 'bg-transparent text-gray-600 border-white/5'}`}>ON</button>
                                                                    <button onClick={() => updateInValue(f.key, f.mapFalse ?? false)} className={`flex-1 py-1 px-4 rounded-lg text-[10px] font-black border transition-all ${config.in?.[f.key] === (f.mapFalse ?? false) ? 'bg-red-600/20 text-red-500 border-red-600/30' : 'bg-transparent text-gray-600 border-white/5'}`}>OFF</button>
                                                                </div>
                                                            ) : (
                                                                <input type={f.type === 'password' ? 'password' : 'text'} className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-3 text-sm focus:border-blue-500/50 outline-none font-mono" value={config.in?.[f.key] || ''} onChange={e => updateInValue(f.key, e.target.value)} placeholder={f.label} />
                                                            )}
                                                        </div>
                                                    ))}
                                                </div>
                                            </div>
                                        ))}
                                    </div>
                                </div>
                            </div>
                        )}

                        {activeTab === 'analysis' && (
                            <div className="h-full flex flex-col space-y-6 overflow-hidden">
                                <div className="flex justify-between items-center">
                                    <div>
                                        <h2 className="text-4xl font-black text-white">Geospatial Data</h2>
                                        <div className="flex items-center gap-4">
                                            <p className="text-gray-500 text-sm">WebGL-accelerated displacement mapping and analysis</p>
                                            <div className="flex items-center gap-2">
                                                {mapPoints.length > 0 && (
                                                    <span className="px-3 py-1 bg-blue-500/10 text-blue-400 text-[10px] font-black rounded-full border border-blue-500/20">
                                                        {mapPoints.length.toLocaleString()} POINTS LOADED
                                                    </span>
                                                )}
                                                <button
                                                    onClick={async () => {
                                                        await loadAnalysisFiles();
                                                        if (selectedFile) loadMapData(selectedFile);
                                                    }}
                                                    className={`p-2 bg-white/5 hover:bg-white/10 rounded-xl transition-all ${loadingData ? 'text-blue-500' : 'text-gray-400'}`}
                                                    title="Refresh Analysis Data"
                                                >
                                                    <RefreshCw className={`w-4 h-4 ${loadingData ? 'animate-spin' : ''}`} />
                                                </button>
                                            </div>
                                        </div>
                                    </div>
                                    <div className="flex gap-4 items-center">
                                        <div className="flex bg-white/5 rounded-xl border border-white/5 p-1">
                                            {(['dark', 'light', 'satellite'] as const).map(b => (
                                                <button
                                                    key={b}
                                                    onClick={() => setBasemap(b)}
                                                    className={`px-3 py-1.5 rounded-lg text-[10px] font-black uppercase tracking-widest transition-all ${basemap === b ? 'bg-blue-600 text-white shadow-lg' : 'text-gray-500 hover:text-gray-300'}`}
                                                >
                                                    {b}
                                                </button>
                                            ))}
                                        </div>
                                        <button
                                            onClick={() => setIs3D(!is3D)}
                                            className={`px-4 py-2 rounded-xl border transition-all text-[10px] font-black uppercase tracking-widest flex items-center gap-2 ${is3D ? 'bg-blue-600 border-blue-600 text-white' : 'border-white/10 text-gray-400 hover:bg-white/5'}`}
                                        >
                                            <Box className="w-3 h-3" /> 3D View
                                        </button>
                                        <button
                                            onClick={() => {
                                                const data = {
                                                    type: "FeatureCollection",
                                                    features: mapPoints.map(p => ({
                                                        type: "Feature",
                                                        geometry: { type: "Point", coordinates: [parseFloat(p.LON), parseFloat(p.LAT)] },
                                                        properties: p
                                                    }))
                                                };
                                                const blob = new Blob([JSON.stringify(data)], { type: 'application/json' });
                                                const url = URL.createObjectURL(blob);
                                                const a = document.createElement('a');
                                                a.href = url;
                                                a.download = `vinsar_export_${selectedFile?.split('/').pop() || 'data'}.geojson`;
                                                a.click();
                                            }}
                                            className="px-4 py-2 rounded-xl border border-white/10 text-[10px] font-black uppercase tracking-widest text-gray-400 hover:bg-white/5 flex items-center gap-2"
                                        >
                                            <Database className="w-3 h-3" /> Export
                                        </button>
                                    </div>
                                </div>

                                <div className="flex-1 flex gap-8 min-h-0 relative">
                                    <div className="w-80 bg-[#11121d] border border-white/5 rounded-3xl flex flex-col overflow-hidden">
                                        <div className="p-6 border-b border-white/5 flex items-center justify-between">
                                            <span className="text-[10px] font-black tracking-widest text-gray-500 uppercase">Available Results</span>
                                            <Filter className="w-4 h-4 text-gray-700" />
                                        </div>
                                        <div className="flex-1 overflow-y-auto p-4 space-y-2">
                                            {dataFiles.map(f => (
                                                <button key={f.path} onClick={() => loadMapData(f.path)} className={`w-full text-left p-4 rounded-2xl transition-all border ${selectedFile === f.path ? 'bg-blue-600 border-blue-600 shadow-xl shadow-blue-600/20' : 'bg-transparent border-transparent hover:bg-white/5'}`}>
                                                    <div className={`text-xs font-bold leading-tight ${selectedFile === f.path ? 'text-white' : 'text-gray-400'}`}>{f.name}</div>
                                                    <div className="text-[9px] mt-1 opacity-50 truncate">{f.folder}</div>
                                                </button>
                                            ))}
                                        </div>
                                    </div>

                                    <div className="flex-1 bg-[#11121d] rounded-3xl border border-white/5 overflow-hidden relative shadow-2xl">
                                        <MapLibrePanel
                                            points={mapPoints}
                                            onPointClick={inspectPoint}
                                            basemap={basemap}
                                            vFilter={vFilter}
                                            is3D={is3D}
                                            profileMode={profileMode}
                                            onProfilePointAdd={(pt) => setProfilePoints(p => [...p, pt])}
                                        />

                                        {/* Floating Control Hub */}
                                        <div className="absolute top-6 left-6 z-20 flex flex-col gap-3">
                                            <button
                                                onClick={() => { setProfileMode(!profileMode); setProfilePoints([]); }}
                                                className={`p-4 rounded-2xl shadow-2xl backdrop-blur-xl border transition-all flex items-center gap-3 ${profileMode ? 'bg-orange-500 border-orange-400 text-white' : 'bg-[#1a1b2a]/90 border-white/10 text-gray-400 hover:text-white'}`}
                                            >
                                                <TrendingUp className="w-5 h-5" />
                                                <span className="text-[10px] font-black uppercase tracking-widest">{profileMode ? 'EXIT PROFILE MODE' : 'PROFILE TOOL'}</span>
                                            </button>
                                        </div>

                                        {/* Profile Results Panel */}
                                        {profileMode && profilePoints.length > 1 && (
                                            <div className="absolute bottom-6 left-6 right-6 z-30 h-48 bg-[#1a1b2a]/95 backdrop-blur-2xl border border-white/10 rounded-[32px] p-8 shadow-2xl animate-in slide-in-from-bottom duration-500">
                                                <div className="flex justify-between items-start mb-4">
                                                    <div>
                                                        <h4 className="text-xs font-black uppercase tracking-widest text-blue-400">Cross-section Profile</h4>
                                                        <p className="text-[9px] text-gray-500">Velocity (mm/y) vs Distance</p>
                                                    </div>
                                                    <button onClick={() => setProfilePoints([])} className="text-gray-500 hover:text-white"><X size={14} /></button>
                                                </div>
                                                <div className="h-24">
                                                    <ResponsiveContainer width="100%" height="100%">
                                                        <LineChart data={profilePoints.map((p, i) => ({ dist: i, val: p.vlos ?? p.VLOS ?? 0 }))}>
                                                            <Line type="monotone" dataKey="val" stroke="#3b82f6" strokeWidth={3} dot={{ r: 4, fill: '#3b82f6' }} />
                                                            <CartesianGrid stroke="#ffffff05" vertical={false} />
                                                            <ChartTooltip />
                                                        </LineChart>
                                                    </ResponsiveContainer>
                                                </div>
                                            </div>
                                        )}

                                        {/* Floating Filter Panel */}
                                        <div className="absolute top-6 right-6 z-20 w-64 bg-[#1a1b2a]/90 backdrop-blur-xl border border-white/10 rounded-2xl p-6 shadow-2xl space-y-4">
                                            <div className="flex items-center justify-between">
                                                <span className="text-[10px] font-black tracking-widest text-blue-400 uppercase">Velocity Filter</span>
                                                <Filter className="w-3 h-3 text-blue-400" />
                                            </div>
                                            <div className="space-y-4">
                                                <div className="flex justify-between text-[10px] font-mono text-gray-500">
                                                    <span>{vFilter[0]} mm/y</span>
                                                    <span>{vFilter[1]} mm/y</span>
                                                </div>
                                                <div className="flex gap-2">
                                                    <input
                                                        type="range" min="-100" max="100" value={vFilter[0]}
                                                        onChange={e => setVFilter([parseInt(e.target.value), vFilter[1]])}
                                                        className="w-full accent-blue-600 h-1 bg-white/10 rounded-lg appearance-none cursor-pointer"
                                                    />
                                                    <input
                                                        type="range" min="-100" max="100" value={vFilter[1]}
                                                        onChange={e => setVFilter([vFilter[0], parseInt(e.target.value)])}
                                                        className="w-full accent-blue-600 h-1 bg-white/10 rounded-lg appearance-none cursor-pointer"
                                                    />
                                                </div>
                                                <div className="bg-white/5 rounded-lg p-3 border border-white/5 space-y-1">
                                                    <div className="flex justify-between items-center">
                                                        <span className="text-[9px] text-gray-500 uppercase font-bold tracking-tighter">Visible Points</span>
                                                        <span className="text-[10px] font-mono text-white">
                                                            {mapPoints.filter(p => {
                                                                const v = p.vlos ?? p.VLOS ?? 0;
                                                                return v >= vFilter[0] && v <= vFilter[1];
                                                            }).length.toLocaleString()}
                                                        </span>
                                                    </div>
                                                </div>
                                            </div>
                                        </div>

                                        {loadingData && (
                                            <div className="absolute inset-0 z-50 bg-black/40 backdrop-blur-md flex items-center justify-center">
                                                <div className="flex flex-col items-center gap-4">
                                                    <RefreshCw className="w-8 h-8 text-blue-500 animate-spin" />
                                                    <span className="text-[10px] font-black tracking-widest text-white uppercase">Processing Points...</span>
                                                </div>
                                            </div>
                                        )}
                                    </div>
                                </div>
                            </div>
                        )}

                        {activeTab === 'analysis' && (
                            <div className="h-full flex flex-col space-y-6 overflow-hidden">
                                <div className="flex justify-between items-center">
                                    <div>
                                        <h2 className="text-4xl font-black text-white">Geospatial Data</h2>
                                        <div className="flex items-center gap-4">
                                            <p className="text-gray-500 text-sm">WebGL-accelerated displacement mapping and analysis</p>
                                            <div className="flex items-center gap-2">
                                                {mapPoints.length > 0 && (
                                                    <span className="px-3 py-1 bg-blue-500/10 text-blue-400 text-[10px] font-black rounded-full border border-blue-500/20">
                                                        {mapPoints.length.toLocaleString()} POINTS LOADED
                                                    </span>
                                                )}
                                                <button
                                                    onClick={async () => {
                                                        await loadAnalysisFiles();
                                                        if (selectedFile) loadMapData(selectedFile);
                                                    }}
                                                    className={`p-2 bg-white/5 hover:bg-white/10 rounded-xl transition-all ${loadingData ? 'text-blue-500' : 'text-gray-400'}`}
                                                    title="Refresh Analysis Data"
                                                >
                                                    <RefreshCw className={`w-4 h-4 ${loadingData ? 'animate-spin' : ''}`} />
                                                </button>
                                            </div>
                                        </div>
                                    </div>
                                    <div className="flex gap-4 items-center">
                                        <div className="flex bg-white/5 rounded-xl border border-white/5 p-1">
                                            {(['dark', 'light', 'satellite'] as const).map(b => (
                                                <button
                                                    key={b}
                                                    onClick={() => setBasemap(b)}
                                                    className={`px-3 py-1.5 rounded-lg text-[10px] font-black uppercase tracking-widest transition-all ${basemap === b ? 'bg-blue-600 text-white shadow-lg' : 'text-gray-500 hover:text-gray-300'}`}
                                                >
                                                    {b}
                                                </button>
                                            ))}
                                        </div>
                                        <button
                                            onClick={() => setIs3D(!is3D)}
                                            className={`px-4 py-2 rounded-xl border transition-all text-[10px] font-black uppercase tracking-widest flex items-center gap-2 ${is3D ? 'bg-blue-600 border-blue-600 text-white' : 'border-white/10 text-gray-400 hover:bg-white/5'}`}
                                        >
                                            <Box className="w-3 h-3" /> 3D View
                                        </button>
                                        <button
                                            onClick={() => {
                                                const data = {
                                                    type: "FeatureCollection",
                                                    features: mapPoints.map(p => ({
                                                        type: "Feature",
                                                        geometry: { type: "Point", coordinates: [parseFloat(p.LON), parseFloat(p.LAT)] },
                                                        properties: p
                                                    }))
                                                };
                                                const blob = new Blob([JSON.stringify(data)], { type: 'application/json' });
                                                const url = URL.createObjectURL(blob);
                                                const a = document.createElement('a');
                                                a.href = url;
                                                a.download = `vinsar_export_${selectedFile?.split('/').pop() || 'data'}.geojson`;
                                                a.click();
                                            }}
                                            className="px-4 py-2 rounded-xl border border-white/10 text-[10px] font-black uppercase tracking-widest text-gray-400 hover:bg-white/5 flex items-center gap-2"
                                        >
                                            <Database className="w-3 h-3" /> Export
                                        </button>
                                    </div>
                                </div>

                                <div className="flex-1 flex gap-8 min-h-0 relative">
                                    <div className="w-80 bg-[#11121d] border border-white/5 rounded-3xl flex flex-col overflow-hidden">
                                        <div className="p-6 border-b border-white/5 flex items-center justify-between">
                                            <span className="text-[10px] font-black tracking-widest text-gray-500 uppercase">Available Results</span>
                                            <Filter className="w-4 h-4 text-gray-700" />
                                        </div>
                                        <div className="flex-1 overflow-y-auto p-4 space-y-2">
                                            {dataFiles.map(f => (
                                                <button key={f.path} onClick={() => loadMapData(f.path)} className={`w-full text-left p-4 rounded-2xl transition-all border ${selectedFile === f.path ? 'bg-blue-600 border-blue-600 shadow-xl shadow-blue-600/20' : 'bg-transparent border-transparent hover:bg-white/5'}`}>
                                                    <div className={`text-xs font-bold leading-tight ${selectedFile === f.path ? 'text-white' : 'text-gray-400'}`}>{f.name}</div>
                                                    <div className="text-[9px] mt-1 opacity-50 truncate">{f.folder}</div>
                                                </button>
                                            ))}
                                        </div>
                                    </div>

                                    <div className="flex-1 bg-[#11121d] rounded-3xl border border-white/5 overflow-hidden relative shadow-2xl">
                                        <MapLibrePanel
                                            points={mapPoints}
                                            onPointClick={inspectPoint}
                                            basemap={basemap}
                                            vFilter={vFilter}
                                            is3D={is3D}
                                            profileMode={profileMode}
                                            onProfilePointAdd={(pt) => setProfilePoints(p => [...p, pt])}
                                        />

                                        {/* Floating Control Hub */}
                                        <div className="absolute top-6 left-6 z-20 flex flex-col gap-3">
                                            <button
                                                onClick={() => { setProfileMode(!profileMode); setProfilePoints([]); }}
                                                className={`p-4 rounded-2xl shadow-2xl backdrop-blur-xl border transition-all flex items-center gap-3 ${profileMode ? 'bg-orange-500 border-orange-400 text-white' : 'bg-[#1a1b2a]/90 border-white/10 text-gray-400 hover:text-white'}`}
                                            >
                                                <TrendingUp className="w-5 h-5" />
                                                <span className="text-[10px] font-black uppercase tracking-widest">{profileMode ? 'EXIT PROFILE MODE' : 'PROFILE TOOL'}</span>
                                            </button>
                                        </div>

                                        {/* Profile Results Panel */}
                                        {profileMode && profilePoints.length > 1 && (
                                            <div className="absolute bottom-6 left-6 right-6 z-30 h-48 bg-[#1a1b2a]/95 backdrop-blur-2xl border border-white/10 rounded-[32px] p-8 shadow-2xl animate-in slide-in-from-bottom duration-500">
                                                <div className="flex justify-between items-start mb-4">
                                                    <div>
                                                        <h4 className="text-xs font-black uppercase tracking-widest text-blue-400">Cross-section Profile</h4>
                                                        <p className="text-[9px] text-gray-500">Velocity (mm/y) vs Distance</p>
                                                    </div>
                                                    <button onClick={() => setProfilePoints([])} className="text-gray-500 hover:text-white"><X size={14} /></button>
                                                </div>
                                                <div className="h-24">
                                                    <ResponsiveContainer width="100%" height="100%">
                                                        <LineChart data={profilePoints.map((p, i) => ({ dist: i, val: p.vlos ?? p.VLOS ?? 0 }))}>
                                                            <Line type="monotone" dataKey="val" stroke="#3b82f6" strokeWidth={3} dot={{ r: 4, fill: '#3b82f6' }} />
                                                            <CartesianGrid stroke="#ffffff05" vertical={false} />
                                                            <ChartTooltip />
                                                        </LineChart>
                                                    </ResponsiveContainer>
                                                </div>
                                            </div>
                                        )}

                                        {/* Floating Filter Panel */}
                                        <div className="absolute top-6 right-6 z-20 w-64 bg-[#1a1b2a]/90 backdrop-blur-xl border border-white/10 rounded-2xl p-6 shadow-2xl space-y-4">
                                            <div className="flex items-center justify-between">
                                                <span className="text-[10px] font-black tracking-widest text-blue-400 uppercase">Velocity Filter</span>
                                                <Filter className="w-3 h-3 text-blue-400" />
                                            </div>
                                            <div className="space-y-4">
                                                <div className="flex justify-between text-[10px] font-mono text-gray-500">
                                                    <span>{vFilter[0]} mm/y</span>
                                                    <span>{vFilter[1]} mm/y</span>
                                                </div>
                                                <div className="flex gap-2">
                                                    <input
                                                        type="range" min="-100" max="100" value={vFilter[0]}
                                                        onChange={e => setVFilter([parseInt(e.target.value), vFilter[1]])}
                                                        className="w-full accent-blue-600 h-1 bg-white/10 rounded-lg appearance-none cursor-pointer"
                                                    />
                                                    <input
                                                        type="range" min="-100" max="100" value={vFilter[1]}
                                                        onChange={e => setVFilter([vFilter[0], parseInt(e.target.value)])}
                                                        className="w-full accent-blue-600 h-1 bg-white/10 rounded-lg appearance-none cursor-pointer"
                                                    />
                                                </div>
                                                <div className="bg-white/5 rounded-lg p-3 border border-white/5 space-y-1">
                                                    <div className="flex justify-between items-center">
                                                        <span className="text-[9px] text-gray-500 uppercase font-bold tracking-tighter">Visible Points</span>
                                                        <span className="text-[10px] font-mono text-white">
                                                            {mapPoints.filter(p => {
                                                                const v = p.vlos ?? p.VLOS ?? 0;
                                                                return v >= vFilter[0] && v <= vFilter[1];
                                                            }).length.toLocaleString()}
                                                        </span>
                                                    </div>
                                                </div>
                                            </div>
                                        </div>

                                        {loadingData && (
                                            <div className="absolute inset-0 z-50 bg-black/40 backdrop-blur-md flex items-center justify-center">
                                                <div className="flex flex-col items-center gap-4">
                                                    <RefreshCw className="w-8 h-8 text-blue-500 animate-spin" />
                                                    <span className="text-[10px] font-black tracking-widest text-white uppercase">Processing Points...</span>
                                                </div>
                                            </div>
                                        )}
                                    </div>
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
                                        className={`px-3 py-1 rounded-full text-[10px] font-black transition-all ${comparisonPoints.some(p => p.CODE === selectedPoint.CODE) ? 'bg-red-500 text-white' : 'bg-blue-600 text-white'}`}
                                    >
                                        {comparisonPoints.some(p => p.CODE === selectedPoint.CODE) ? '- REMOVE FROM COMPARISON' : '+ ADD TO COMPARISON'}
                                    </button>
                                </div>
                            </div>
                            <div className="flex gap-4">
                                {comparisonPoints.length > 0 && (
                                    <button onClick={() => setCompareMode(!compareMode)} className={`px-6 py-2 rounded-xl border text-[10px] font-black transition-all ${compareMode ? 'bg-purple-600 border-purple-600' : 'border-white/10 hover:bg-white/5'}`}>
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
                                            { l: 'Mean Velocity', v: `${(selectedPoint?.vlos ?? selectedPoint?.VLOS ?? 0).toFixed(2)} mm/yr`, c: (selectedPoint?.vlos ?? selectedPoint?.VLOS ?? 0) < 0 ? 'text-red-400' : 'text-green-400' },
                                            { l: 'Latitude', v: (selectedPoint?.lat ?? selectedPoint?.LAT ?? 0).toFixed(6) },
                                            { l: 'Longitude', v: (selectedPoint?.lon ?? selectedPoint?.LON ?? 0).toFixed(6) },
                                            { l: 'Epochs', v: selectedPoint?.total_epochs ?? tsData.length },
                                        ].map((s, i) => (
                                            <div key={i} className="bg-white/2 border border-white/5 rounded-3xl p-6">
                                                <div className="text-gray-500 text-[10px] font-black uppercase tracking-widest mb-1">{s.l}</div>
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
                                                <span className="text-[10px] font-black text-white">{p.CODE}</span>
                                                <span className={`text-xs font-bold ${(p.vlos ?? p.VLOS ?? 0) < 0 ? 'text-red-400' : 'text-green-400'}`}>{(p.vlos ?? p.VLOS ?? 0).toFixed(2)}</span>
                                                <button onClick={() => setComparisonPoints(comparisonPoints.filter(cp => cp.CODE !== p.CODE))}><X className="w-3 h-3 text-gray-500" /></button>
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
                                                <ReferenceLine y={0} stroke="#ffffff20" />
                                                {comparisonPoints.map((p, i) => (
                                                    <Line
                                                        key={p.CODE}
                                                        type="monotone"
                                                        data={p.tsData}
                                                        dataKey="value"
                                                        name={p.CODE}
                                                        stroke={['#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6'][i % 5]}
                                                        strokeWidth={2}
                                                        dot={false}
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
                        <div className="flex-1 overflow-auto p-10 font-mono text-[11px] bg-[#08090f] leading-relaxed">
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
function MapLibrePanel({ points, onPointClick, basemap, vFilter, is3D, profileMode, onProfilePointAdd }: {
    points: any[], onPointClick: (pt: any) => void, basemap: 'dark' | 'light' | 'satellite',
    vFilter: [number, number], is3D: boolean, profileMode?: boolean, onProfilePointAdd?: (pt: any) => void
}) {
    const mapContainer = useRef<HTMLDivElement>(null);
    const map = useRef<maplibregl.Map | null>(null);
    const pointsRef = useRef(points);
    const onPointClickRef = useRef(onPointClick);
    const vFilterRef = useRef(vFilter);
    const is3DRef = useRef(is3D);

    useEffect(() => { pointsRef.current = points; }, [points]);
    useEffect(() => { onPointClickRef.current = onPointClick; }, [onPointClick]);
    useEffect(() => { vFilterRef.current = vFilter; }, [vFilter]);
    useEffect(() => { is3DRef.current = is3D; }, [is3D]);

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
                        'circle-color': [
                            'interpolate',
                            ['linear'],
                            ['coalesce', ['get', 'VLOS'], 0],
                            -20, '#d73027', -10, '#fdae61', 0, '#abd9e9', 10, '#313695', 20, '#006837'
                        ],
                        'circle-stroke-width': 1,
                        'circle-stroke-color': '#00000030',
                        'circle-opacity': 0.8
                    }
                });

                // Apply initial filters
                if (vFilterRef.current) {
                    m.setFilter('points-layer', [
                        'all',
                        ['>=', ['coalesce', ['get', 'VLOS'], 0], vFilterRef.current[0]],
                        ['<=', ['coalesce', ['get', 'VLOS'], 0], vFilterRef.current[1]]
                    ]);
                }

                m.on('click', 'points-layer', (e: any) => {
                    if (e.features?.[0]) {
                        const props = e.features[0].properties;
                        if (profileMode) {
                            onProfilePointAdd?.(props);
                        } else {
                            onPointClickRef.current(props);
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
                        console.log("MapLibrePanel: Fitting bounds on initial load");
                        m.fitBounds(bounds, { padding: 80, animate: false });
                    }
                }
            }
        };

        m.on('load', setupLayers);
        m.on('styledata', () => {
            if (m.isStyleLoaded() && !m.getSource('points')) setupLayers();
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
    }, [is3D]);

    useEffect(() => {
        const m = map.current;
        if (!m) return;
        try {
            m.setFilter('points-layer', [
                'all',
                ['>=', ['coalesce', ['get', 'VLOS'], 0], vFilter[0]],
                ['<=', ['coalesce', ['get', 'VLOS'], 0], vFilter[1]]
            ]);
        } catch (e) { }
    }, [vFilter]);

    useEffect(() => {
        if (!mapContainer.current) return;
        const m = map.current;
        if (m) {
            m.setStyle(getStyle(basemap));
        }
    }, [basemap]);

    useEffect(() => {
        const m = map.current;
        if (!m || !m.isStyleLoaded()) return;

        const source = m.getSource('points') as maplibregl.GeoJSONSource;
        if (source) {
            console.log("MapLibrePanel: Updating data dynamically. Count:", points.length);
            source.setData({
                type: 'FeatureCollection',
                features: points.map(pt => ({
                    type: 'Feature',
                    geometry: { type: 'Point', coordinates: [parseFloat(pt.LON), parseFloat(pt.LAT)] },
                    properties: pt
                }))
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

    return <div ref={mapContainer} className="w-full h-full" />;
}

export default App;
