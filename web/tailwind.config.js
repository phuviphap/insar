/** @type {import('tailwindcss').Config} */
export default {
    content: [
        "./index.html",
        "./src/**/*.{js,ts,jsx,tsx}",
    ],
    theme: {
        extend: {
            colors: {
                background: '#0a0a0a',
                foreground: '#ededed',
                primary: {
                    DEFAULT: '#3b82f6',
                    foreground: '#ffffff',
                },
                secondary: {
                    DEFAULT: '#1f2937',
                    foreground: '#cbd5e1',
                },
                accent: {
                    DEFAULT: '#8b5cf6',
                    foreground: '#ffffff',
                },
            },
            animation: {
                'pulse-slow': 'pulse 4s cubic-bezier(0.4, 0, 0.6, 1) infinite',
            },
            fontFamily: {
                sans: ['Futura', 'Futura PT', 'Century Gothic', 'Jost', 'sans-serif'],
            }
        },
    },
    plugins: [],
}
