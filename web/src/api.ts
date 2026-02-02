import axios from 'axios';

const api = axios.create({
    baseURL: '/api',
});

export const getStatus = () => api.get('/status');
export const getConfig = () => api.get('/config');
export const updateConfig = (data: any) => api.post('/config', data);
export const startProcess = () => api.post('/start');
export const stopProcess = () => api.post('/queue/stop');
export const getLogs = () => api.get('/logs'); // Global logs
export const getDashboardStats = () => api.get('/stats/dashboard');

// Queue API
export const getQueue = (params?: any) => api.get('/queue', { params });
export const addTask = (config: any) => api.post('/queue/add', { config });
export const startQueue = () => api.post('/queue/start');
export const stopQueue = () => api.post('/queue/stop');
export const runTask = (taskId: string) => api.post(`/queue/run_task/${taskId}`);
export const cancelTask = (taskId: string) => api.post(`/queue/cancel_task/${taskId}`);
export const deleteTask = (taskId: string) => api.post(`/queue/delete_task/${taskId}`);
export const getTaskLogs = (taskId: string) => api.get(`/logs/${taskId}`);

// Data Analysis API
export const getDataFiles = () => api.get('/data/files');
export const loadData = (path: string) => api.post('/data/load', { path });
export const getTimeseries = (path: string, code: any) => api.post('/data/timeseries', { path, code });

export default api;
